"""Turn an RL experiment yaml + overrides into checked job folders for rl_egs/launch.sh (login node; feature 19).

The RL counterpart of grid.py, with the same grid rules, output and folder names; it uses grid.py's helpers.

  launch.sh train <experiment.yaml> [overrides]                 ->  main_train
      Expands the grid, checks every job, writes <output_root>/<run_name>[-<idx>]/rl_run_config.yaml (+ git_rev).
  launch.sh train <run folder>/rl_run_config.yaml [slurm.* overrides]   ->  main_resume
      Continue a run that stopped, from its last checkpoint. Writes nothing.
  launch.sh score <experiment.yaml> [overrides]                 ->  main_score
      One job that scores the training sources: <output_root>/scores/<score name>/rl_run_config.yaml.
  launch.sh inf <run folder>/rl_run_config.yaml [overrides]     ->  main_inf
      Decode the test sets with a finished run's model/: <run folder>/inf/<inf_name>/inf_config.yaml, an ordinary
      inference config (conf/, hydra_config.py) for egs/job.sh inf. Overrides are that config's keys, as for SFT.

A run folder keeps verl's checkpoints in checkpoints/. verl continues from what it finds there, so an experiment yaml
is refused when its folder has some: that would silently mix two runs.

stdout is bash for launch.sh (JOBS, SBATCH_ARGS); messages go to stderr.
"""

import os
import sys
import tempfile

from hydra import compose, initialize_config_dir
from hydra._internal.core_plugins.basic_sweeper import BasicSweeper
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf

from hfmt import grid
from hfmt.rl_config import check_config, register_configs
from hfmt.rl_data import count_references, info_path, sibling
from hfmt.rl_rewards import load_term
from hfmt.rl_score_server import GLOTLID, needed_servers, python_of

SAVED = "rl_run_config"     # not run_config: the SFT tools must not take an RL run for one of theirs
CHECKPOINTS = "checkpoints"
LATEST = "latest_checkpointed_iteration.txt"    # verl writes it last, so it names a complete checkpoint
FULL_LR_LIMIT = 1e-5


def _compose(exp_dir, exp_name, overrides, with_hydra=False):
    """Compose an experiment with rl_conf/ on the search path. Exits with Hydra's message on an error."""
    conf_dir = os.path.join(os.environ["HFMT_ROOT"], "rl_conf")
    try:
        with initialize_config_dir(config_dir=exp_dir, version_base=None):
            return compose(exp_name, overrides=overrides + [f"hydra.searchpath=[file://{conf_dir}]"],
                           return_hydra_config=with_hydra)
    except Exception as e:
        sys.exit(f"rl_grid: {' '.join(overrides)}\n{e}")


def _resolve_parquet(cfg, exp_dir):
    """Make both parquet paths absolute; a file name is looked up in the experiment's folder."""
    for key in ("train_parquet", "dev_parquet"):
        cfg[key] = os.path.normpath(os.path.join(exp_dir, cfg[key]))
        if not os.path.isfile(cfg[key]):
            name = os.path.basename(cfg[key]).split(".")
            how = f" filter={name[1]}" if len(name) == 3 and name[1] not in ("base", "dev", "scores") else ""
            sys.exit(f"rl_grid: {key} {cfg[key]} doesn't exist; make it with: bash rl_egs/launch.sh data <this yaml>{how}")


def _check_references(cfg):
    """Every row needs a reward term it can use, and the metric that picks the best step needs dev rows it can score.
    Returns one line per file with its row counts."""
    try:
        needs_reference = all([load_term(name)[1] for name, weight in cfg.reward.terms.items() if weight])
        counts = {path: count_references(path) for path in (cfg.train_parquet, cfg.dev_parquet)}
    except Exception as e:
        sys.exit(f"rl_grid: {e}")
    for path, (rows, with_reference) in counts.items():
        if cfg.require_reference and with_reference == 0:
            sys.exit(f"rl_grid: require_reference=true, but no row of {path} has a reference")
        if needs_reference and not cfg.require_reference and with_reference < rows:
            sys.exit(f"rl_grid: {rows - with_reference} of {rows} rows of {path} have no reference, and every reward term "
                     f"({', '.join(cfg.reward.terms)}) needs one. Set require_reference: true to leave these rows out, "
                     "or add a term that works without a reference")
    rows, with_reference = counts[cfg.train_parquet]
    usable = with_reference if cfg.require_reference else rows
    if usable < cfg.train.sources_per_step:
        sys.exit(f"rl_grid: train.sources_per_step={cfg.train.sources_per_step}, but {cfg.train_parquet} has only {usable} "
                 "usable rows")
    if cfg.train.metric_for_best_model in ("bleu", "chrf") and counts[cfg.dev_parquet][1] == 0:
        sys.exit(f"rl_grid: train.metric_for_best_model={cfg.train.metric_for_best_model} needs references, and "
                 f"{cfg.dev_parquet} has none; use reward")
    return [f"{key}: {cfg[key]} ({rows} rows, {with_reference} with a reference)"
            for key in ("train_parquet", "dev_parquet") for rows, with_reference in [counts[cfg[key]]]]


def _check_servers(cfg):
    """The scoring servers run in environments of their own, which must be installed."""
    install = {"comet": "comet_quality", "language": "cpu"}
    for name, model in needed_servers(cfg).items():
        if not os.path.isfile(python_of(name)):
            sys.exit(f"rl_grid: the reward needs the {name} server, and its environment isn't installed: "
                     f"bash dataset_preprocessing/install.sh {install[name]}")
        if name == "language" and not os.path.isfile(model):
            sys.exit(f"rl_grid: reward.target_language needs GlotLID, and {model} doesn't exist: "
                     f"hf download {GLOTLID[0]} {GLOTLID[2]} --revision {GLOTLID[1]}")
    if "cometkiwi" in cfg.reward.terms and cfg.reward.target_language is None:
        print("rl_grid: WARNING: cometkiwi without reward.target_language: a translation into another language may score "
              "well", file=sys.stderr)


def _check_checkpoint(cfg):
    """The checkpoint must hold full weights. Warn if it was trained with another instruction."""
    path = cfg.checkpoint
    if os.path.isabs(path) and not os.path.exists(path):
        sys.exit(f"rl_grid: checkpoint {path} doesn't exist (a run not finished or merged yet?)")
    if not os.path.isdir(path):
        return                           # a hub id
    run_config = os.path.join(os.path.dirname(os.path.abspath(path)), "run_config.yaml")
    if os.path.isfile(os.path.join(path, "adapter_config.json")):
        sys.exit(f"rl_grid: checkpoint {path} is a LoRA adapter, and RL needs full weights. Merge it first:\n"
                 f"  bash egs/launch.sh merge {run_config}\nthen set checkpoint to the model_merged/ beside it")
    if os.path.isfile(run_config):
        trained_with = OmegaConf.load(run_config).get("instruction")
        if trained_with is not None and trained_with != cfg.instruction:
            grid._log(f"WARNING: instruction {cfg.instruction!r} differs from the checkpoint's {trained_with!r}")


def _check_filtered_file(cfg):
    """Warn if the training file was filtered for another checkpoint, instruction or reward."""
    info = info_path(cfg.train_parquet)
    made_for = OmegaConf.load(info).get("scored_with") if os.path.isfile(info) else None
    if made_for is None:
        return
    for key, value in (("checkpoint", cfg.checkpoint), ("instruction", cfg.instruction), ("reward", dict(cfg.reward.terms))):
        if made_for[key] != value:
            grid._log(f"WARNING: {cfg.train_parquet} was filtered with {key} {made_for[key]}, and this run has {value}")


def compose_experiment(exp_dir, exp_name, job):
    """Compose one job, resolve it and check its values. Exits with a message on any problem."""
    cfg = _compose(exp_dir, exp_name, job)
    try:
        OmegaConf.resolve(cfg)
        missing = OmegaConf.missing_keys(cfg)
        if missing:
            raise ValueError(f"missing values: {sorted(missing)}")
        check_config(cfg)
    except Exception as e:
        hint = (f"\nCreate {exp_dir}/local_setting.sh (see local_setting.sh.example)"
                if "HFMT_DATA_ROOT" in str(e) else "")
        sys.exit(f"rl_grid: {' '.join(job)}\n{e}{hint}")
    return cfg


def _compose_checked(exp_dir, exp_name, job, train_parquet=None):
    """``compose_experiment`` and every other check that needs no GPU. Returns the config and a description of its data
    files. ``train_parquet`` replaces the experiment's."""
    cfg = compose_experiment(exp_dir, exp_name, job)
    if cfg.filter is not None:
        sys.exit("rl_grid: filter is only for launch.sh data; to train on a filtered file, set train_parquet to it")
    cfg.train_parquet = train_parquet or cfg.train_parquet
    _resolve_parquet(cfg, exp_dir)
    _check_filtered_file(cfg)
    data_files = _check_references(cfg)
    _check_checkpoint(cfg)
    _check_servers(cfg)
    if os.sep in cfg.env or not os.path.isfile(os.path.join(grid.ENVS_DIR, cfg.env, ".complete")):
        sys.exit(f"rl_grid: env={cfg.env} is not installed in {grid.ENVS_DIR}; "
                 f"run: bash install/install_env.sh {cfg.env}")
    if cfg.lora is None and cfg.train.learning_rate > FULL_LR_LIMIT:
        grid._log(f"WARNING: train.learning_rate={cfg.train.learning_rate} without LoRA: at 1e-4 a full fine-tune "
                  "collapsed in its first step (features/19_verl_setup/data.md)")
    return cfg, data_files


def _save(job_dir, cfg, git_rev):
    """Write rl_run_config.yaml, a complete config that the schema checks again when the job loads it, and git_rev."""
    if os.path.exists(job_dir):
        grid._log(f"WARNING: {job_dir} exists; reusing it")
    os.makedirs(job_dir, exist_ok=True)
    with open(os.path.join(job_dir, f"{SAVED}.yaml"), "w") as f:
        f.write("defaults:\n  - rl_base_config\n  - _self_\n\n" + OmegaConf.to_yaml(cfg))
    with open(os.path.join(job_dir, "git_rev"), "w") as f:
        f.write(git_rev + "\n")


def _expand(exp_dir, exp_name, args, parsed, parser):
    """The grid, by grid.main_sft's rules: (jobs as lists of overrides, the keys that vary)."""
    plain = [a for a, o in zip(args, parsed) if not o.is_sweep_override()]
    params = _compose(exp_dir, exp_name, plain, with_hydra=True).hydra.sweeper.params or {}
    overrides = parser.parse_overrides([f"{k}={v}" for k, v in params.items()] + args)
    jobs = BasicSweeper.split_arguments(overrides, None)[0]
    swept = {o.get_key_element(): o.is_sweep_override() for o in overrides}      # the last one for a key counts
    swept = [k for k, is_sweep in swept.items() if is_sweep]
    for key in swept:
        if key == "env" or key.startswith("slurm."):
            sys.exit(f"rl_grid: {key} can't be a grid axis (one sbatch array and environment per launch)")
    return jobs, swept


def main_train(exp_dir, exp_name, args, parsed, parser):
    """Expand the grid, check every job, then write one run folder per job."""
    jobs, swept = _expand(exp_dir, exp_name, args, parsed, parser)
    checked = [_compose_checked(exp_dir, exp_name, job) for job in jobs]
    cfgs = [cfg for cfg, _ in checked]
    for line in dict.fromkeys(line for _, data_files in checked for line in data_files):      # each file once
        grid._log(line)

    n, width = len(cfgs), len(str(len(cfgs) - 1))
    job_dirs = []
    for idx, cfg in enumerate(cfgs):
        cfg.output_root = os.path.abspath(cfg.output_root or os.path.join(exp_dir, "outputs"))
        job_dirs.append(os.path.join(cfg.output_root, cfg.run_name if n == 1 else f"{cfg.run_name}-{idx:0{width}d}"))
    for job_dir in job_dirs:
        for name in (CHECKPOINTS, "model"):
            if os.path.exists(os.path.join(job_dir, name)):
                sys.exit(f"rl_grid: {job_dir} already holds a run ({name}/). Use a new run_name, or continue it with\n"
                         f"  bash rl_egs/launch.sh train {job_dir}/{SAVED}.yaml")

    git_rev, lines = grid._git_rev(), []
    for idx, (job, cfg, job_dir) in enumerate(zip(jobs, cfgs, job_dirs)):
        _save(job_dir, cfg, git_rev)
        lines.append(f"{idx}: " + " ".join(o for o in job if o.split("=", 1)[0] in swept))
        grid._log(f"  {idx}: {job_dir}  {lines[-1].split(': ', 1)[1]}")
    run_name, root = cfgs[0].run_name, cfgs[0].output_root
    if n > 1:
        with open(os.path.join(root, f"{run_name}.grid.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    grid._log(f"{n} job(s)")

    index = f"%{width}a" if width > 1 else "%a"
    log = os.path.join(job_dirs[0], "slurm-%A.out") if n == 1 else \
        os.path.join(root, f"{run_name}-{index}", "slurm-%A_%a.out")
    grid._print_jobs(job_dirs, cfgs[0].slurm, run_name, log)


def main_resume(run_dir, args, parsed):
    """Continue a run in its own folder with its saved config; only slurm.* may change. Writes nothing."""
    if any(o.is_sweep_override() or not o.get_key_element().startswith("slurm.") for o in parsed):
        sys.exit("rl_grid: resume only takes single slurm.* overrides (use the experiment yaml to change a run)")
    if os.path.isdir(os.path.join(run_dir, "model")):
        sys.exit(f"rl_grid: resume: {run_dir} already finished (model/ exists)")
    latest = os.path.join(run_dir, CHECKPOINTS, LATEST)
    if not os.path.isfile(latest):
        sys.exit(f"rl_grid: resume: no complete checkpoint in {run_dir}/{CHECKPOINTS}; delete the folder and launch the "
                 "experiment again")
    cfg, _ = _compose_checked(run_dir, SAVED, args)
    with open(latest) as f:
        grid._log(f"resuming {run_dir} from step {f.read().strip()} of {cfg.train.max_steps}")
    rev_file = os.path.join(run_dir, "git_rev")
    saved_rev = open(rev_file).read().strip() if os.path.isfile(rev_file) else "unknown"
    if saved_rev != grid._git_rev():
        grid._log(f"WARNING: code changed since launch (git_rev {saved_rev} -> {grid._git_rev()})")
    grid._print_jobs([run_dir], cfg.slurm, os.path.basename(run_dir), os.path.join(run_dir, "slurm-%A.out"))


# What decides the scores. A job folder that has other values for these holds another job's scores.
SCORING_KEYS = ("checkpoint", "instruction", "train_parquet", "require_reference", "reward", "rollout", "score")


def main_score(exp_dir, exp_name, args, parsed, parser):
    """Check the experiment and write the folder of its scoring job. The same launch again continues a job that stopped."""
    if len(_expand(exp_dir, exp_name, args, parsed, parser)[0]) > 1:
        sys.exit("rl_grid: score takes one experiment at a time, not a grid")
    cfg, data_files = _compose_checked(exp_dir, exp_name, args, train_parquet=sibling(f"{exp_dir}/{exp_name}.yaml", "base"))
    cfg.score.name = cfg.score.name or cfg.run_name
    if "." in cfg.score.name or os.sep in cfg.score.name:
        sys.exit(f"rl_grid: run_name={cfg.run_name} can't name a scores file; set score.name")
    result = sibling(f"{exp_dir}/{exp_name}.yaml", f"scores.{cfg.score.name}")
    if os.path.exists(result):
        sys.exit(f"rl_grid: {result} exists already. Filter with it, set another score.name, or delete it first")
    cfg.output_root = os.path.abspath(cfg.output_root or os.path.join(exp_dir, "outputs"))
    job_dir = os.path.join(cfg.output_root, "scores", cfg.score.name)
    saved = os.path.join(job_dir, f"{SAVED}.yaml")
    if os.path.isfile(saved):
        before = OmegaConf.load(saved)
        changed = [key for key in SCORING_KEYS if before.get(key) != cfg[key]]
        if changed:
            sys.exit(f"rl_grid: {job_dir} holds scores made with another {', '.join(changed)}. Set another score.name, or "
                     "delete the folder first")
        grid._log(f"continuing the scoring in {job_dir}")
    grid._log(data_files[0])
    _save(job_dir, cfg, grid._git_rev())
    grid._log(f"scores: {result}")
    grid._print_jobs([job_dir], cfg.slurm, f"score_{cfg.score.name}", os.path.join(job_dir, "slurm-%A.out"))


def inference_experiment(cfg, run_dir):
    """The experiment for grid.py's checks that decodes with ``run_dir``'s ``model/``. ``env`` and ``slurm`` stay
    inference's own defaults: the run's are for verl. ``model/`` holds full weights also after LoRA training, so it is
    the ``checkpoint``, and the peft option only sets the precision: bf16 after LoRA, fp32 after a full fine-tune."""
    data = {"train": {"src": [], "trg": []}, "dev": {"src": [], "trg": []}}     # inference doesn't read these
    # Without test files, an empty block: Hydra can't override keys inside a null one.
    data["test"] = {"src": []} if cfg.data.get("test") is None else OmegaConf.to_container(cfg.data.test)
    return {"defaults": ["config", {"override peft": "full_finetune" if cfg.get("lora") is None else "lora_default"}, "_self_"],
            "run_name": os.path.basename(run_dir), "output_root": os.path.dirname(run_dir),
            "checkpoint": os.path.join(run_dir, "model"), "instruction": cfg.instruction, "data": data,
            "decode": {"max_length": cfg.rollout.max_prompt_length, "max_new_tokens": cfg.rollout.max_new_tokens}}


def main_inf(run_dir, args, parsed):
    """Prepare one inference job that decodes the test sets with the run's ``model/``, as SFT runs are decoded."""
    if any(o.is_sweep_override() for o in parsed):
        sys.exit("rl_grid: inf: comma lists aren't allowed (one model per call; loop in the shell)")
    if not os.path.isdir(os.path.join(run_dir, "model")):
        sys.exit(f"rl_grid: inf: no trained model in {run_dir}/model (a run not finished yet?)")
    experiment = inference_experiment(OmegaConf.load(os.path.join(run_dir, f"{SAVED}.yaml")), run_dir)
    grid.register_configs()              # inference's schema, beside ours
    with tempfile.TemporaryDirectory() as folder:       # Hydra composes files only
        OmegaConf.save(OmegaConf.create(experiment), os.path.join(folder, "rl_inference.yaml"))
        cfg = grid._compose_checked(folder, "rl_inference", args)
    if cfg.data.test is None or not cfg.data.test.src:
        sys.exit("rl_grid: inf: the run has no test files; give some: 'data.test.src=[/path/x]' 'data.test.trg=[/path/y]'")
    inf_dir = os.path.join(run_dir, "inf", cfg.inf_name)
    grid._save(inf_dir, grid.INF_SAVED, cfg, grid._git_rev())
    grid._log(f"  0: {inf_dir}")
    grid._print_jobs([inf_dir], cfg.slurm, f"{os.path.basename(run_dir)}-inf", os.path.join(inf_dir, "slurm-%A.out"))


def main(argv, kind="train"):
    """``<yaml> [overrides...]``"""
    exp_path, args = os.path.abspath(argv[0]), argv[1:]
    exp_dir, exp_name = os.path.dirname(exp_path), os.path.basename(exp_path).removesuffix(".yaml")
    if exp_name == "config":
        sys.exit(f"rl_grid: {exp_path}: an experiment can't be named config.yaml (clashes with rl_conf/config.yaml)")
    if not os.path.isfile(exp_path):
        sys.exit(f"rl_grid: experiment not found: {exp_path}")
    if exp_name == "run_config":
        sys.exit(f"rl_grid: {exp_path} is an SFT or CPT run; use egs/launch.sh")
    register_configs()
    parser = OverridesParser.create()
    parsed = parser.parse_overrides(args)
    if kind == "inf":
        if exp_name != SAVED:
            sys.exit(f"rl_grid: inf takes a finished run's {SAVED}.yaml; to decode a checkpoint that RL didn't train, use "
                     "egs/launch.sh inf")
        return main_inf(exp_dir, args, parsed)
    if kind == "score":
        if exp_name == SAVED:
            sys.exit("rl_grid: score takes an experiment yaml; the same launch again continues a job that stopped")
        return main_score(exp_dir, exp_name, args, parsed, parser)
    if exp_name == SAVED:
        return main_resume(exp_dir, args, parsed)
    return main_train(exp_dir, exp_name, args, parsed, parser)


if __name__ == "__main__":
    main(sys.argv[2:], kind=sys.argv[1])
