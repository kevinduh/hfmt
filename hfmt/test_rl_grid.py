"""Tests for the RL config and launcher (feature 19_verl_setup): rl_config.py, rl_grid.py, rl_conf/, rl_egs/*.sh.

No GPU, verl or real data: environments and parquet files are made-up empty files, and job.sh runs with stand-ins for
nvidia-smi, MPS and Python. Run standalone:
    HFMT_ROOT=$(pwd) python hfmt/test_rl_grid.py
"""

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile

from omegaconf import OmegaConf

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HFMT_DATA_ROOT"] = "/dummy/data/fr-en"
sys.path.insert(0, ROOT)
from hfmt import grid, rl_grid  # noqa: E402
from hfmt.rl_data import write_parquet  # noqa: E402

EXAMPLE = os.path.join(ROOT, "rl_egs/mmtc/fr-en/rl_grpo.yaml")


def touch(*parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


grid.ENVS_DIR = tempfile.mkdtemp()
touch(grid.ENVS_DIR, OmegaConf.load(os.path.join(ROOT, "rl_conf/config.yaml")).env, ".complete")


def parquet(folder, name, references=("a", "b"), copies=50):
    """A made-up parquet file with ``copies`` rows per reference."""
    path = os.path.join(folder, name)
    write_parquet([{"source": "x", "reference": r, "file": 0, "line": i} for i, r in enumerate(references * copies, 1)], path, {})
    return path


PARQUET = tempfile.mkdtemp()
BASE = parquet(PARQUET, "dataset.base.parquet")
HARD = parquet(PARQUET, "dataset.hard.parquet")
DEV = parquet(PARQUET, "dataset.dev.parquet")


def call(*argv):
    """rl_grid.main; returns (stdout, stderr). SystemExit propagates."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rl_grid.main(list(argv))
    return out.getvalue(), err.getvalue()


def run(*overrides, exp=EXAMPLE, out=None, train=BASE):
    """Launch the example; returns (output_root, job folder names, stdout, stderr)."""
    out = out or tempfile.mkdtemp()
    extra = [f"train_parquet={train}"] if train else []
    dev = train and os.path.join(os.path.dirname(train), os.path.basename(train).split(".")[0] + ".dev.parquet")
    extra += [f"dev_parquet={dev if dev and os.path.isfile(dev) else DEV}"] if train else []
    stdout, stderr = call(exp, *extra, *overrides, f"output_root={out}")
    return out, sorted(d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))), stdout, stderr


def refused(message, *overrides, **kwargs):
    """The launch must stop with this text in its message, and write nothing."""
    out = tempfile.mkdtemp()
    try:
        run(*overrides, out=out, **kwargs)
    except SystemExit as e:
        assert message in str(e), f"expected {message!r} in: {e}"
        assert os.listdir(out) == [], f"wrote {os.listdir(out)}"
        return
    raise AssertionError(f"not refused: {overrides}")


def saved(out, name="rl_grpo"):
    return OmegaConf.load(os.path.join(out, name, "rl_run_config.yaml"))


def experiment(text):
    """The example with yaml lines added, in a folder of its own."""
    folder = tempfile.mkdtemp()
    for name in ("dataset.yaml", "rl_grpo.yaml"):
        with open(os.path.join(ROOT, "rl_egs/mmtc/fr-en", name)) as f, open(os.path.join(folder, name), "w") as g:
            g.write(f.read() + (text if name == "rl_grpo.yaml" else ""))
    return os.path.join(folder, "rl_grpo.yaml")


def test_example_is_one_job_with_a_complete_config():
    out, dirs, stdout, stderr = run()
    assert dirs == ["rl_grpo"] and "WARNING" not in stderr
    assert "--array=0-0%4" in stdout and "--gres=gpu:a100:1" in stdout and "--mem=64G" in stdout
    assert "--requeue --open-mode=append" in stdout and f"--output={out}/rl_grpo/slurm-%A.out" in stdout
    text = open(os.path.join(out, "rl_grpo", "rl_run_config.yaml")).read()
    assert "${" not in text and text.startswith("defaults:\n  - rl_base_config\n  - _self_\n")
    cfg = saved(out)
    assert (cfg.train_parquet, cfg.dev_parquet, cfg.output_root) == (BASE, DEV, out)
    assert cfg.algo.name == "grpo" and dict(cfg.reward.terms) == {"sentence_bleu": 1.0} and cfg.lora.r == 8
    assert os.path.isfile(os.path.join(out, "rl_grpo", "git_rev"))


def test_parquet_names_are_relative_to_the_experiment():
    exp = experiment("")
    refused("dataset.base.parquet doesn't exist", exp=exp, train=None)
    parquet(os.path.dirname(exp), "dataset.base.parquet")
    refused("dataset.dev.parquet doesn't exist", exp=exp, train=None)
    parquet(os.path.dirname(exp), "dataset.dev.parquet")
    out, _, _, printed = run(exp=exp, train=None)
    folder = os.path.dirname(exp)
    assert (saved(out).train_parquet, saved(out).dev_parquet) == \
        (f"{folder}/dataset.base.parquet", f"{folder}/dataset.dev.parquet")
    assert f"dev_parquet: {folder}/dataset.dev.parquet (100 rows, 100 with a reference)" in printed
    with open(exp) as f:
        text = f.read()
    with open(exp, "w") as f:                                             # dev is never guessed
        f.write(re.sub(r"(?m)^dev_parquet:.*\n", "", text))
    refused("missing values: ['dev_parquet']", exp=exp, train=None)


def test_grid():
    out, dirs, stdout, _ = run("train.learning_rate=1e-5,3e-5", "lora.r=8,16")
    assert dirs == [f"rl_grpo-{i}" for i in range(4)] and "--array=0-3%4" in stdout
    assert [(saved(out, d).train.learning_rate, saved(out, d).lora.r) for d in dirs] == \
        [(1e-5, 8), (1e-5, 16), (3e-5, 8), (3e-5, 16)]
    assert open(os.path.join(out, "rl_grpo.grid.txt")).read().splitlines()[2] == "2: train.learning_rate=3e-05 lora.r=8"
    assert "rl_grpo-%a/slurm-%A_%a.out" in stdout


def test_grid_from_the_experiment_file_and_over_files():
    exp = experiment("\nhydra:\n  sweeper:\n    params:\n      train.seed: 1,2,3\n")
    assert len(run(exp=exp)[1]) == 3
    assert run("train.seed=2", exp=exp)[1] == ["rl_grpo"]                 # one value pins the axis
    out, dirs, _, _ = run(f"train_parquet={BASE},{HARD}", f"dev_parquet={DEV}", train=None)
    assert [saved(out, d).train_parquet for d in dirs] == [BASE, HARD]
    assert [saved(out, d).dev_parquet for d in dirs] == [DEV, DEV]
    refused("can't be a grid axis", "slurm.mem_gb=32,64")
    refused("can't be a grid axis", "env=a,b")


def test_every_option_composes():
    for group in ("algo", "reward", "train", "lora"):
        for name in os.listdir(os.path.join(ROOT, "rl_conf", group)):
            run(f"{group}={name.removesuffix('.yaml')}")
    assert saved(run("lora=none", "train.learning_rate=1e-6")[0]).lora is None


def test_config_refusals():
    for message, override in [
        ("Could not override 'train.typo'", "train.typo=1"),
        ("algo.name=foo", "algo.name=foo"),
        ("algo.clip_ratio=0", "algo.clip_ratio=0"),
        ("algo.clip_ratio_high=-1", "algo.clip_ratio_high=-1"),
        ("only dapo uses it, not grpo", "algo.max_replaced=2"),
        ("only drgrpo uses it, not grpo", "algo.loss_scale_factor=2"),
        ("dapo needs a number of at least 0", "algo.name=dapo"),
        ("drgrpo needs a number of at least 1", "algo.name=drgrpo"),
        ("lr_scheduler_type=linear", "train.lr_scheduler_type=linear"),
        ("metric_for_best_model=ter", "train.metric_for_best_model=ter"),
        ("must be at least 1", "train.eval_steps=0"),
        ("needs at least 2", "train.samples_per_source=1"),
        ("sources_per_update=10", "train.sources_per_update=10"),
        ("train.save_steps=15", "train.save_steps=15"),
        ("one sequence can have 1280 tokens", "train.max_tokens_per_pass=1000"),
        ("has only 100 usable rows", "train.sources_per_step=128"),
        ("must be above 0: greedy", "rollout.temperature=0"),
        ("must be between 0 and 1", "rollout.gpu_memory_utilization=1.5"),
        ("every weight is 0", "reward.terms.sentence_bleu=0"),
        ("can't be negative", "reward.terms.sentence_bleu=-1"),
        ("max_source_copy=1.5", "reward.max_source_copy=1.5"),
        ("must be a GlotLID label", "reward.target_language=en"),
        ("needs the term cometkiwi", "train.metric_for_best_model=cometkiwi"),
        ("target_modules is empty", "lora.target_modules=[]"),
        ("V100s are not supported", "slurm.gres=gpu:v100:1"),
        ("name the GPU type", "slurm.gres=gpu:1"),
        ("is not installed", "env=no-such-env"),
    ]:
        refused(message, override)
    run("train.save_steps=10", "slurm.gres=gpu:l40s:1")                   # near misses that are fine


def test_missing_values_and_data_root():
    exp = experiment("")
    text = open(exp).read()
    with open(exp, "w") as f:
        f.write(re.sub(r"(?m)^instruction:.*\n", "", text))
    refused("missing values: ['instruction']", exp=exp)
    root = os.environ.pop("HFMT_DATA_ROOT")
    try:
        refused("local_setting.sh")
    finally:
        os.environ["HFMT_DATA_ROOT"] = root


def test_reward_terms():
    function = os.path.join(tempfile.mkdtemp(), "mine.py")
    with open(function, "w") as f:
        f.write("def fluency(source, hypothesis, reference):\n    return 1.0\nfluency.needs_reference = False\n"
                "def chrf(source, hypothesis, reference):\n    return 1.0\n")
    out = run(exp=experiment(f"reward:\n  terms:\n    chrf: 0.5\n    {function}:fluency: 2\n"))[0]
    assert dict(saved(out).reward.terms) == {"sentence_bleu": 1.0, "chrf": 0.5, f"{function}:fluency": 2.0}
    refused("unknown term blue", exp=experiment("reward:\n  terms:\n    blue: 1\n"))
    refused("absolute path of an existing file", exp=experiment("reward:\n  terms:\n    /no/such.py:fluency: 1\n"))


    refused("has no function nothing", exp=experiment(f"reward:\n  terms:\n    {function}:nothing: 1\n"))
    refused("a name of its own", exp=experiment(f"reward:\n  terms:\n    chrf: 1\n    {function}:chrf: 1\n"))


def test_rows_without_a_reference():
    def files(train, dev):
        folder = tempfile.mkdtemp()
        parquet(folder, "d.dev.parquet", dev)
        return parquet(folder, "d.base.parquet", train)

    some, none, full = ("a", None, "b", None, None), (None, None), ("a", "b")
    refused("150 of 250 rows", train=files(some, full))                       # BLEU only: 3 rows have no usable term
    refused("100 of 100 rows", train=files(full, none))
    run("require_reference=true", train=files(some, full))
    refused("no row of", "require_reference=true", train=files(none, full))
    # With a term that needs no reference, all rows can be used.
    mine = os.path.join(tempfile.mkdtemp(), "mine.py")
    with open(mine, "w") as f:
        f.write("def fluency(source, hypothesis, reference):\n    return 1.0\nfluency.needs_reference = False\n")
    exp = experiment(f"reward:\n  terms:\n    {mine}:fluency: 1\n")
    run(exp=exp, train=files(some, some))
    refused("metric_for_best_model=bleu needs references", exp=exp, train=files(none, none))
    run("train.metric_for_best_model=reward", exp=exp, train=files(none, none))
    refused("not a readable parquet file", train=touch(tempfile.mkdtemp(), "d.base.parquet"))


def test_references_may_be_null_but_lists_must_match():
    cfg = saved(run("data.train.trg=[null]")[0])
    assert list(cfg.data.train.trg) == [None]
    refused("data.train.trg has 2 entries for 1", "data.train.trg=[null,null]")
    refused("data.dev.trg has 0 entries for 1", "data.dev.trg=[]")
    refused("data.test.trg has 2 entries for 1", "data.test.trg=[null,null]")


def test_verl_block_refuses_what_could_send_data_out():
    for text in ("trainer:\n    logger: [wandb]", "trainer:\n    log_val_generations: 5", "trainer.logger: [mlflow]",
                 "actor_rollout_ref:\n    rollout:\n      trace:\n        backend: weave",
                 "actor_rollout_ref.rollout.trace.backend: weave"):
        refused("could send data out", exp=experiment(f"\nverl:\n  {text}\n"))
    out = run(exp=experiment("\nverl:\n  actor_rollout_ref:\n    actor:\n      ppo_epochs: 2\n"))[0]
    assert saved(out).verl.actor_rollout_ref.actor.ppo_epochs == 2


def test_comet_and_language_servers_are_checked():
    installed = rl_grid.python_of
    here = tempfile.mkdtemp()
    os.environ["HF_HUB_CACHE"] = here
    try:
        rl_grid.python_of = lambda name: os.path.join(here, name)
        refused("install.sh comet_quality", "reward=cometkiwi")
        touch(here, "comet")
        refused("install.sh cpu", "reward=bleu_cometkiwi", "reward.target_language=eng_Latn")
        touch(here, "language")
        refused("hf download cis-lmu/glotlid", "reward.target_language=eng_Latn")
        touch(rl_grid.needed_servers(OmegaConf.create({"reward": {"terms": {}, "target_language": "x"}}))["language"])
        out, _, _, err = run("reward=bleu_cometkiwi", "reward.target_language=eng_Latn", "train.metric_for_best_model=cometkiwi")
        assert "WARNING: cometkiwi" not in err and saved(out).reward.comet_model == "Unbabel/wmt22-cometkiwi-da"
        assert "WARNING: cometkiwi" in run("reward=cometkiwi")[3]
        # CometKiwi works on rows without references, but not if it is only logged.
        folder = tempfile.mkdtemp()
        none = parquet(folder, "d.base.parquet", (None,), copies=100)
        parquet(folder, "d.dev.parquet", (None,))
        run("reward=cometkiwi", "train.metric_for_best_model=cometkiwi", train=none)
        refused("have no reference", "reward=bleu_cometkiwi", "reward.terms.cometkiwi=0", "train.metric_for_best_model=reward", train=none)
    finally:
        rl_grid.python_of = installed
        del os.environ["HF_HUB_CACHE"]


def test_verl_block_cannot_replace_our_trainer():
    for text in ("trainer:\n    v1:\n      trainer_mode: colocate_async", "trainer.v1.trainer_mode: separate_async"):
        refused("sync trainer only", exp=experiment(f"\nverl:\n  {text}\n"))
    out = run(exp=experiment("\nverl:\n  trainer:\n    v1:\n      sampler:\n        poll_interval: 1.0\n"))[0]
    assert saved(out).verl.trainer.v1.sampler.poll_interval == 1.0


def test_checkpoint_checks():
    sft = tempfile.mkdtemp()
    with open(os.path.join(sft, "run_config.yaml"), "w") as f:
        f.write("instruction: Translate French to English\n")
    touch(sft, "model", "adapter_config.json")
    touch(sft, "model_merged", "config.json")
    refused(f"egs/launch.sh merge {sft}/run_config.yaml", f"checkpoint={sft}/model")
    refused("doesn't exist", f"checkpoint={sft}/nothing")
    assert "WARNING" not in run(f"checkpoint={sft}/model_merged")[3]
    assert "differs from the checkpoint's" in run(f"checkpoint={sft}/model_merged", "instruction=Translate")[3]


def test_full_fine_tune_warns_about_a_high_learning_rate():
    assert "collapsed" in run("lora=none", "train.learning_rate=1e-4")[3]
    assert "collapsed" not in run("lora=none", "train.learning_rate=1e-6")[3]
    assert "collapsed" not in run("train.learning_rate=1e-4")[3]


def test_a_folder_with_a_run_is_not_reused():
    out = run()[0]
    assert "reusing it" in run(out=out)[3]                               # never started: fine
    config = os.path.join(out, "rl_grpo", "rl_run_config.yaml")
    before = open(config).read()
    os.makedirs(os.path.join(out, "rl_grpo", "checkpoints"))
    try:
        run("train.seed=7", out=out)
    except SystemExit as e:
        assert "already holds a run" in str(e) and config in str(e)
    else:
        raise AssertionError("an experiment was launched into a folder with checkpoints")
    assert open(config).read() == before


def test_resume():
    out = run()[0]
    folder = os.path.join(out, "rl_grpo")
    config = os.path.join(folder, "rl_run_config.yaml")

    def stops(message, *overrides):
        try:
            call(config, *overrides)
        except SystemExit as e:
            assert message in str(e), str(e)
        else:
            raise AssertionError(f"not refused: {message}")

    stops("no complete checkpoint")
    os.makedirs(os.path.join(folder, "checkpoints", "global_step_20"))
    stops("no complete checkpoint")                                      # cut off while saving
    with open(os.path.join(folder, "checkpoints", "latest_checkpointed_iteration.txt"), "w") as f:
        f.write("20")
    before = {n: os.stat(os.path.join(folder, n)).st_mtime_ns for n in os.listdir(folder)}
    stdout, stderr = call(config, "slurm.gres=gpu:h200:1")
    assert f"JOBS=({folder})" in stdout and "--gres=gpu:h200:1" in stdout and "from step 20 of 200" in stderr
    assert {n: os.stat(os.path.join(folder, n)).st_mtime_ns for n in os.listdir(folder)} == before
    stops("only takes single slurm", "train.max_steps=300")
    stops("only takes single slurm", "slurm.mem_gb=32,64")
    os.makedirs(os.path.join(folder, "model"))
    stops("already finished")


def test_sft_side_and_rl_side_stay_apart():
    for name in ("grid", "hydra_config", "sft_translation", "cpt_monotext_bitext", "train_common", "inf_translation",
                 "merge_model", "mt_model"):
        text = open(os.path.join(ROOT, "hfmt", f"{name}.py")).read()
        assert not re.search(r"\brl_|\bverl\b", text), f"{name}.py mentions the RL code"
    # run_status.py lists SFT/CPT runs by their run_config.yaml; an RL run folder isn't one.
    out = run()[0]
    result = subprocess.run([sys.executable, os.path.join(ROOT, "tools/run_status.py"), out], capture_output=True, text=True)
    assert "no run folders" in result.stderr + result.stdout, result
    # An SFT launch refuses an RL experiment, and an RL launch an SFT one.
    with contextlib.redirect_stderr(io.StringIO()):
        try:
            grid.main([EXAMPLE, f"output_root={tempfile.mkdtemp()}"])
        except SystemExit:
            pass
        else:
            raise AssertionError("egs/launch.sh accepted an RL experiment")
    refused("", exp=os.path.join(ROOT, "egs/mmtc/fr-en/sft_lora.yaml"), train=None)


def test_git_ignores_data_files():
    paths = [f"rl_egs/mmtc/fr-en/{n}" for n in ("dataset.base.parquet", "dataset.base.info.yaml", "local_setting.sh",
                                               "rl_new.yaml", "outputs/x/rl_run_config.yaml")]
    kept = ["rl_egs/mmtc/fr-en/dataset.yaml", "rl_egs/mmtc/fr-en/local_setting.sh.example", "rl_conf/config.yaml"]
    result = subprocess.run(["git", "-C", ROOT, "check-ignore", "--no-index", *paths, *kept], capture_output=True, text=True)
    assert result.stdout.split() == paths, result


def fake_root(mps_works=True, exit_code=0, kind="train"):
    """A root folder with the real job.sh and stand-ins that write what they are asked to do into calls.log."""
    root = tempfile.mkdtemp()
    log = os.path.join(root, "calls.log")
    os.makedirs(os.path.join(root, "install"))
    os.makedirs(os.path.join(root, "bin"))
    with open(os.path.join(root, "install/path.sh"), "w") as f:
        f.write(f'echo "env $HFMT_ENV" >> {log}\nexport PATH={root}/bin:$PATH\n')
    scripts = {
        "nvidia-smi": "echo 'Fake GPU, Exclusive_Process'",
        "nvidia-cuda-mps-control": f'if [ "$1" = -d ]; then echo "mps start" >> {log}; else echo "mps $(cat)" >> {log}; fi',
        "python": f'''case "$*" in
            *hfmt.rl_translation*) echo "train $* rocr=${{ROCR_VISIBLE_DEVICES-unset}} cuda=$CUDA_VISIBLE_DEVICES ray=$RAY_ADDRESS" >> {log}; exit {exit_code} ;;
            *hfmt.rl_data*) echo "score $*" >> {log} ;;
            *subprocess*) echo "two processes" >> {log}; exit {0 if mps_works else 1} ;;
            *) echo "gpu check" >> {log} ;;
        esac''',
    }
    for name, body in scripts.items():
        with open(os.path.join(root, "bin", name), "w") as f:
            f.write("#!/bin/bash\n" + body + "\n")
        os.chmod(os.path.join(root, "bin", name), 0o755)
    folders = []
    for i in range(2):
        folders.append(os.path.join(root, f"run-{i}"))
        os.makedirs(folders[i])
        with open(os.path.join(folders[i], "rl_run_config.yaml"), "w") as f:
            f.write(f"run_name: x\nenv: env-{i}\n")
    env = {**os.environ, "HFMT_ROOT": root, "SLURM_JOB_ID": "1", "SLURM_ARRAY_TASK_ID": "1", "TMPDIR": tempfile.mkdtemp(),
           "ROCR_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "3"}
    result = subprocess.run(["bash", os.path.join(ROOT, "rl_egs/job.sh"), kind, *folders], env=env, capture_output=True, text=True)
    return result, open(log).read().splitlines(), folders


def test_job_sh_prepares_the_gpu_and_cleans_up():
    result, calls, folders = fake_root()
    train = f"train -m hfmt.rl_translation {folders[1]} rocr=unset cuda=0 ray=local"
    assert calls == ["env env-1", "gpu check", "mps start", "two processes", train, "mps quit"], (calls, result.stderr)
    assert result.returncode == 0
    result, calls, _ = fake_root(exit_code=3)                            # a failed run fails the job, and MPS still stops
    assert result.returncode == 3 and calls[-1] == "mps quit"
    result, calls, folders = fake_root(kind="score")
    assert calls[-2:] == [f"score -m hfmt.rl_data score {folders[1]}", "mps quit"] and result.returncode == 0
    result, calls, _ = fake_root(mps_works=False)
    assert result.returncode == 1 and "can't share the GPU" in result.stderr
    assert calls[-1] == "mps quit" and not any(c.startswith("train") for c in calls)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS {name}")
        except BaseException as e:  # noqa: BLE001 (SystemExit from rl_grid is a failure here too)
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
