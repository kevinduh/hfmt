"""RL data as parquet files, shared by many runs (feature 19_verl_setup). Three steps, the last two optional:

    python -m hfmt.rl_data data <experiment or dataset yaml>                      (launch.sh data; login node)
    python -m hfmt.rl_data score <job folder>                                     (launch.sh score, through job.sh; GPU)
    python -m hfmt.rl_data data <experiment yaml> filter=<option> [overrides]     (launch.sh data; login node, seconds)

1. ``convert`` reads the text files of ``data.train`` and ``data.dev`` and writes, next to the dataset yaml and named after
   it, ``<dataset>.base.parquet`` and ``<dataset>.dev.parquet``. One row per source line: ``source``, ``reference`` (null if
   there is none), and where it came from: ``file`` (index in the yaml's src list) and ``line`` (from 1). There is no prompt
   in it: hfmt/rl_trainer.py builds that from the experiment's instruction when verl loads the file, so one file serves every
   instruction, checkpoint and reward.
2. ``score`` samples ``score.samples`` translations of a random subset of the base file with vLLM, with the experiment's
   checkpoint, instruction and ``rollout`` settings, and scores them with its reward: what the first training step would see.
   ``<dataset>.scores.<name>.parquet`` has one row per source, numbers only: ``file``, ``line``, ``has_reference``, and lists
   with one value per sample: ``reward``, ``term_<label>`` (null if the row can't use the term), ``check_<name>`` (1: failed).
   The job folder keeps parts/ of PART_SOURCES sources until the result is written, so a job started again continues.
3. ``filter_sources`` picks sources from these scores and writes ``<dataset>.<option>.parquet``, rows of the base file. GRPO
   learns from differences between translations of one source, so first the sources whose rewards differ most are kept
   (``keep_spread``), then the hardest and easiest of these are dropped, by mean reward. All thresholds are shares, so they
   mean the same for every reward. Sources with and without a reference are picked separately: their rewards have different
   terms. The reward's weights may differ from those of the scoring; its terms may not.

Each file has an ``.info.yaml`` that says how it was made, and none is overwritten. The files hold dataset text (the scores
don't): they stay on this machine and out of git. What is printed is numbers only.
"""

import glob
import hashlib
import logging
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from omegaconf import OmegaConf

from hfmt.rl_config import CHECKS, RLDataConfig
from hfmt.rl_rewards import combine, load_term, weigh

COLUMNS = ("source", "reference", "file", "line")
RESERVED = ("base", "dev", "scores")      # names that a filtered file can't have
PART_SOURCES = 5000
VLLM_MEMORY = 0.6           # share of the GPU while scoring: no trainer runs beside it, only the scoring servers
SCORING_THREADS = 64


# ---- text files -> parquet ----

def _read_lines(path):
    """The lines of a text file, split at newlines only (as ``wc -l`` counts them)."""
    with open(path, encoding="utf-8", newline="\n") as f:
        return [line.rstrip("\r\n") for line in f]


def read_bitext(bitext):
    """Rows of all files of one split. Returns ``(rows, inputs)``: ``inputs`` has the counts of each file for the info
    yaml. A blank source line is dropped, and a blank reference line means that the row has none."""
    rows, inputs = [], []
    for i, (src_file, trg_file) in enumerate(zip(bitext.src, bitext.trg)):
        sources = _read_lines(src_file)
        references = _read_lines(trg_file) if trg_file is not None else [""] * len(sources)
        if len(sources) != len(references):
            raise ValueError(f"{src_file} has {len(sources)} lines, but {trg_file} has {len(references)}")
        kept = [{"source": s, "reference": r if r.strip() else None, "file": i, "line": n}
                for n, (s, r) in enumerate(zip(sources, references), 1) if s.strip()]
        inputs.append({"src": src_file, "trg": trg_file, "lines": len(sources),
                       "dropped_blank_source": len(sources) - len(kept),
                       "without_reference": sum(row["reference"] is None for row in kept)})
        rows += kept
    return rows, inputs


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def info_path(parquet_path):
    return parquet_path.removesuffix(".parquet") + ".info.yaml"


def write_parquet(rows, path, info):
    """Write the rows and the info yaml beside them. Each file gets its name only once it is complete."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([("source", pa.string()), ("reference", pa.string()), ("file", pa.int32()), ("line", pa.int32())])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path + ".tmp")
    info = {"created": datetime.now().isoformat(timespec="seconds"), **info, "rows": len(rows),
            "rows_with_reference": sum(row["reference"] is not None for row in rows), "sha256": sha256(path + ".tmp")}
    with open(info_path(path), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(info)))
    os.replace(path + ".tmp", path)
    return info


def write_table(table, path, info):
    """Write a table of numbers (scores) and its info yaml, as ``write_parquet`` does for text."""
    import pyarrow.parquet as pq
    pq.write_table(table, path + ".tmp")
    info = {"created": datetime.now().isoformat(timespec="seconds"), **info, "sources": len(table),
            "sha256": sha256(path + ".tmp")}
    with open(info_path(path), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(info)))
    os.replace(path + ".tmp", path)


def sibling(yaml_path, name):
    """The parquet file ``<dataset>.<name>.parquet`` of an experiment's (or its own) dataset yaml."""
    return f"{find_dataset_yaml(yaml_path).removesuffix('.yaml')}.{name}.parquet"


def count_references(path):
    """``(rows, rows with a reference)`` of a parquet file; ValueError if it isn't one of ours."""
    import pyarrow.parquet as pq
    try:
        names = pq.read_schema(path).names
    except Exception as e:
        raise ValueError(f"{path} is not a readable parquet file: {e}") from e
    missing = [name for name in COLUMNS if name not in names]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}: was it made by rl_egs/launch.sh data?")
    column = pq.read_table(path, columns=["reference"]).column(0)
    return len(column), len(column) - column.null_count


def load_dataset_yaml(path):
    """The ``data`` block of a dataset yaml, checked against the schema."""
    loaded = OmegaConf.load(path)
    if "defaults" in loaded or "train" not in loaded:
        raise ValueError(f"{path} is not a dataset yaml (train, dev and their src and trg lists at the top level)")
    cfg = OmegaConf.create({"data": OmegaConf.structured(RLDataConfig)})
    cfg = OmegaConf.merge(cfg, {"data": loaded})
    OmegaConf.resolve(cfg)
    missing = OmegaConf.missing_keys(cfg)
    if missing:
        raise ValueError(f"missing values: {sorted(missing)}")
    for name in ("train", "dev"):
        bitext = cfg.data[name]
        if len(bitext.src) != len(bitext.trg):
            raise ValueError(f"{name}.trg has {len(bitext.trg)} entries for {len(bitext.src)} src files: "
                             "give one per src file (null = no references)")
    return cfg.data


def find_dataset_yaml(path):
    """The dataset yaml of an experiment: the one that its defaults name (``- dataset``, ``- ../dataset``), whatever it
    is called. A dataset yaml is returned as it is."""
    path = os.path.abspath(path)
    defaults = OmegaConf.load(path).get("defaults")
    if defaults is None:
        return path
    names = [d for d in defaults if isinstance(d, str) and d not in ("config", "_self_")]
    if len(names) != 1:
        raise ValueError(f"{path}: its defaults must name one dataset yaml, found {names or 'none'}")
    return os.path.normpath(os.path.join(os.path.dirname(path), names[0].removesuffix(".yaml") + ".yaml"))


def convert(yaml_path):
    """``launch.sh data``: write both parquet files. Reads everything before it writes anything."""
    yaml_path = find_dataset_yaml(yaml_path)
    stem = yaml_path.removesuffix(".yaml")
    if "." in os.path.basename(stem):
        raise ValueError(f"{yaml_path}: a dataset yaml's name can't have another dot (it names the parquet files)")
    outputs = {"train": f"{stem}.base.parquet", "dev": f"{stem}.dev.parquet"}
    existing = [path for path in outputs.values() if os.path.exists(path)]
    if existing:
        raise ValueError(f"already made: {' '.join(existing)}\nNothing was changed. Delete them to make them again; "
                         "runs that used them then can't be repeated exactly.")
    data = load_dataset_yaml(yaml_path)
    splits = {name: read_bitext(data[name]) for name in outputs}
    for name, (rows, _) in splits.items():
        if not rows:
            raise ValueError(f"data.{name} has no rows")
    for name, path in outputs.items():
        rows, inputs = splits[name]
        info = write_parquet(rows, path, {"made_by": "rl_egs/launch.sh data", "dataset_yaml": yaml_path, "inputs": inputs})
        dropped = sum(i["dropped_blank_source"] for i in inputs)
        print(f"{path}: {info['rows']} rows, {info['rows_with_reference']} with a reference"
              + (f" ({dropped} lines without a source dropped)" if dropped else ""))


# ---- scoring, for the difficulty filter ----

def select_sources(path, require_reference, max_sources, seed):
    """A random subset of the base file's rows, in random order, so that any first part of it is one too."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    if require_reference:
        table = table.filter(pc.is_valid(table["reference"]))
    n = len(table) if max_sources is None else min(max_sources, len(table))
    return table.take(random.Random(seed).sample(range(len(table)), n)).to_pylist()


def render_prompts(tokenizer, instruction, sources):
    """The prompts' tokens, as in training."""
    from hfmt.mt_model import CHAT_TEMPLATE_KWARGS, format_input_prompt
    return [tokenizer.apply_chat_template(format_input_prompt(instruction, source), tokenize=True, add_generation_prompt=True,
                                          return_dict=False, **CHAT_TEMPLATE_KWARGS) for source in sources]


def make_generator(cfg):
    """A function (prompts as tokens, one seed per prompt) -> for each prompt, the tokens of its samples."""
    from transformers import AutoConfig
    from vllm import LLM, SamplingParams
    rollout = cfg.rollout
    has_vision = hasattr(AutoConfig.from_pretrained(cfg.checkpoint), "vision_config")
    images = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if has_vision else {}
    llm = LLM(cfg.checkpoint, dtype="bfloat16", max_model_len=rollout.max_prompt_length + rollout.max_new_tokens,
              gpu_memory_utilization=VLLM_MEMORY, seed=cfg.score.seed, **images)

    def generate(prompts, seeds):
        params = [SamplingParams(n=cfg.score.samples, temperature=rollout.temperature, top_p=rollout.top_p,
                                 max_tokens=rollout.max_new_tokens, seed=seed, detokenize=False) for seed in seeds]
        results = llm.generate([{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False)
        return [[sample.token_ids for sample in result.outputs] for result in results]
    return generate


def score_rows(cfg, rows, tokenizer, generate):
    """Sample and score translations of ``rows``. Returns the result's rows and how many prompts were too long."""
    prompts = render_prompts(tokenizer, cfg.instruction, [row["source"] for row in rows])
    fits = [len(prompt) <= cfg.rollout.max_prompt_length for prompt in prompts]
    rows, prompts = ([x for x, ok in zip(items, fits) if ok] for items in (rows, prompts))
    # A source's samples depend on the seed and the source only, not on the part it is in.
    seeds = [random.Random(f"{cfg.score.seed} {row['file']} {row['line']}").randrange(2 ** 31) for row in rows]
    samples = generate(prompts, seeds)

    # Also loads the terms' files here, once, before the threads need them.
    names = {"reward": "score", **{f"term_{label}": label for label in (load_term(term)[2] for term in cfg.reward.terms)},
             **{f"check_{name}": name for name in CHECKS}}

    def reward(job):
        row, tokens = job
        return combine(cfg.reward.terms, row["source"], tokenizer.decode(tokens, skip_special_tokens=True), row["reference"],
                       cfg.reward.target_language, cfg.reward.max_source_copy)
    with ThreadPoolExecutor(SCORING_THREADS) as pool:
        scored = list(pool.map(reward, [(row, tokens) for row, own in zip(rows, samples) for tokens in own]))
    size, result = cfg.score.samples, []
    if len(scored) != size * len(rows):
        raise RuntimeError(f"{len(scored)} samples for {len(rows)} sources")
    for i, row in enumerate(rows):
        own = scored[i * size:(i + 1) * size]
        result.append({"file": row["file"], "line": row["line"], "has_reference": row["reference"] is not None,
                       **{column: [s[key] for s in own] if key in own[0] else None for column, key in names.items()}})
    return result, len(fits) - len(rows)


def _table(rows, columns):
    import pyarrow as pa
    numbers = pa.list_(pa.float64())
    kinds = {"file": pa.int32(), "line": pa.int32(), "has_reference": pa.bool_()}
    return pa.Table.from_pylist(rows, schema=pa.schema([(c, kinds.get(c, numbers)) for c in columns]))


def score_in_parts(cfg, run_dir, rows, tokenizer, make_generate):
    """Score all rows, saving each part. ``make_generate`` is called only if a part is missing. Returns the number of
    prompts left out."""
    import pyarrow.parquet as pq
    folder = os.path.join(run_dir, "parts")
    os.makedirs(folder, exist_ok=True)
    parts = [rows[i:i + PART_SOURCES] for i in range(0, len(rows), PART_SOURCES)]
    generate, too_long = None, 0
    for i, part in enumerate(parts):
        path = os.path.join(folder, f"{i:05d}.parquet")
        if not os.path.exists(path):
            generate = generate or make_generate()
            start = time.time()
            result, left_out = score_rows(cfg, part, tokenizer, generate)
            if not result:
                raise RuntimeError(f"all {left_out} prompts of a part are longer than rollout.max_prompt_length")
            table = _table(result, list(result[0])).replace_schema_metadata({"too_long": str(left_out)})
            pq.write_table(table, path + ".tmp")
            os.replace(path + ".tmp", path)
            logging.info(f"part {i + 1} of {len(parts)}: {len(part)} sources in {time.time() - start:.0f} s")
        too_long += int(pq.read_schema(path).metadata[b"too_long"])
    return too_long


def quantiles(values):
    """One line: where the values lie."""
    values = sorted(values)
    at = lambda q: values[round(q * (len(values) - 1))]
    return "  ".join(f"{name} {at(q):.3f}" for name, q in (("smallest", 0), ("10 %", .1), ("25 %", .25), ("median", .5),
                                                          ("75 %", .75), ("90 %", .9), ("largest", 1)))


def describe(table):
    """Lines that say how mean and spread of the rewards are distributed. Numbers only."""
    lines = []
    for has_reference in (True, False):
        rows = [row for row in table.to_pylist() if row["has_reference"] == has_reference]
        if not rows:
            continue
        lines.append(f"{len(rows)} sources {'with' if has_reference else 'without'} a reference, "
                     f"{len(rows[0]['reward'])} translations each")
        for column in (c for c in table.column_names if c == "reward" or c.startswith("term_")):
            values = [row[column] for row in rows if row[column] is not None]
            if values:
                lines.append(f"  {column}, mean of a source:    {quantiles(map(statistics.mean, values))}")
                lines.append(f"  {column}, spread of a source:  {quantiles(map(statistics.pstdev, values))}")
        for column in (c for c in table.column_names if c.startswith("check_") and rows[0][c] is not None):
            lines.append(f"  {column.removeprefix('check_')}: {sum(sum(row[column]) for row in rows):.0f} translations")
        same = sum(max(row["reward"]) == min(row["reward"]) for row in rows)
        lines.append(f"  sources whose translations all have the same reward: {same}")
    return lines


def score(run_dir):
    """``launch.sh score``, on the GPU node: score the sources and write the scores file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from hfmt.mt_model import load_tokenizer
    from hfmt.rl_score_server import needed_servers, servers
    from hfmt.rl_translation import load_run_config
    run_dir = os.path.abspath(run_dir)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(run_dir, "rl_data.log"))])
    cfg = load_run_config(run_dir)
    result = f"{cfg.train_parquet.removesuffix('.base.parquet')}.scores.{cfg.score.name}.parquet"
    if os.path.exists(result):
        sys.exit(f"rl_data: {result} exists already")
    base_sha, sha_file = sha256(cfg.train_parquet), os.path.join(run_dir, "base.sha256")
    if os.path.isfile(sha_file) and open(sha_file).read() != base_sha:
        sys.exit(f"rl_data: {cfg.train_parquet} changed since this job began; delete {run_dir} and launch it again")
    with open(sha_file, "w") as f:
        f.write(base_sha)

    rows = select_sources(cfg.train_parquet, cfg.require_reference, cfg.score.max_sources, cfg.score.seed)
    logging.info(f"{len(rows)} sources, {cfg.score.samples} translations each")
    with servers(needed_servers(cfg), run_dir):
        too_long = score_in_parts(cfg, run_dir, rows, load_tokenizer(cfg.checkpoint), lambda: make_generator(cfg))
    paths = sorted(glob.glob(os.path.join(run_dir, "parts", "*.parquet")))
    table = pa.concat_tables([pq.read_table(path).replace_schema_metadata(None) for path in paths])
    table = table.sort_by([("file", "ascending"), ("line", "ascending")])
    write_table(table, result, {
        "made_by": "rl_egs/launch.sh score", "job_folder": run_dir, "base": cfg.train_parquet, "base_sha256": base_sha,
        "prompts_too_long": too_long, "checkpoint": cfg.checkpoint, "instruction": cfg.instruction,
        "reward": OmegaConf.to_container(cfg.reward), "rollout": OmegaConf.to_container(cfg.rollout),
        "samples": cfg.score.samples, "seed": cfg.score.seed, "require_reference": cfg.require_reference})
    for path in paths:
        os.remove(path)
    logging.info(f"{result}: {len(table)} sources; {too_long} left out, their prompts are too long\n" + "\n".join(describe(table)))


# ---- the difficulty filter ----

def rewards_of(row, terms):
    """The rewards of one source's samples, with the weights in ``terms``."""
    values = {name.removeprefix("term_"): v for name, v in row.items() if name.startswith("term_") and v is not None}
    failed = [row[f"check_{name}"] for name in CHECKS if row.get(f"check_{name}") is not None]
    rewards = [weigh(terms, {label: v[i] for label, v in values.items()}, any(f[i] for f in failed))
               for i in range(len(row["reward"]))]
    if None in rewards:
        raise ValueError("a source has no value for any term with a weight above 0 (no reference?)")
    return rewards


def pick(rewards, chosen):
    """The indices of the sources to keep, in order, and the reward values that the shares came to."""
    share = lambda part, n: int(part * n + 0.5)
    spread, mean = ([f(r) for r in rewards] for f in (statistics.pstdev, statistics.mean))
    kept = sorted(range(len(rewards)), key=lambda i: (-spread[i], i))[:share(chosen.keep_spread, len(rewards))]
    if not kept:
        return [], {}
    limits = {"smallest_spread": round(min(spread[i] for i in kept), 4)}
    kept.sort(key=lambda i: (mean[i], i))
    kept = kept[share(chosen.drop_hardest, len(kept)):len(kept) - share(chosen.drop_easiest, len(kept))]
    if kept:
        limits.update(smallest_mean=round(mean[kept[0]], 4), largest_mean=round(mean[kept[-1]], 4))
    return sorted(kept), limits


def check_scores(cfg, info, base):
    """The scores must be of this base file and of what the experiment would sample."""
    if sha256(base) != info.base_sha256:
        raise ValueError(f"{base} changed since it was scored")
    reward = info.reward
    pairs = [("checkpoint", info.checkpoint, cfg.checkpoint), ("instruction", info.instruction, cfg.instruction),
             ("reward.max_source_copy", reward.max_source_copy, cfg.reward.max_source_copy),
             ("reward.target_language", reward.target_language, cfg.reward.target_language),
             ("reward.terms (names)", sorted(reward.terms), sorted(cfg.reward.terms))]
    pairs += [(f"rollout.{key}", info.rollout[key], cfg.rollout[key]) for key in ("temperature", "top_p", "max_new_tokens")]
    for key, scored, ours in pairs:
        if scored != ours:
            raise ValueError(f"scored with {key} {scored}, but the experiment has {ours}")


def filter_sources(exp_path, args):
    """``launch.sh data <experiment yaml> filter=<option>``: write the filtered training file."""
    import pyarrow.parquet as pq

    from hfmt import rl_grid
    from hfmt.rl_config import register_configs
    exp_path = os.path.abspath(exp_path)
    register_configs()
    exp_dir, exp_name = os.path.dirname(exp_path), os.path.basename(exp_path).removesuffix(".yaml")
    options = [a.split("=", 1)[1] for a in args if a.startswith("filter=")]
    if len(options) != 1 or options[0] in ("null", ""):
        raise ValueError("data takes overrides only together with one filter=<option of rl_conf/filter/>")
    if "defaults" not in OmegaConf.load(exp_path):
        raise ValueError("a filter needs the experiment yaml, not the dataset yaml: scores belong to a checkpoint")
    cfg = rl_grid.compose_experiment(exp_dir, exp_name, args)
    name = cfg.filter_name or options[0]
    if name in RESERVED:
        raise ValueError(f"{name} can't name a filtered file; set filter_name")
    base, out = sibling(exp_path, "base"), sibling(exp_path, name)
    scores = sibling(exp_path, f"scores.{cfg.score.name or cfg.run_name}")
    if os.path.exists(out):
        raise ValueError(f"already made: {out}\nNothing was changed. Set filter_name, or delete it; runs that used it then "
                         "can't be repeated exactly.")
    if not os.path.isfile(scores):
        others = [p.split(".scores.")[1].removesuffix(".parquet") for p in sorted(glob.glob(sibling(exp_path, "scores.*")))]
        raise ValueError(f"{scores} doesn't exist. Make it with: bash rl_egs/launch.sh score <this yaml>"
                         + (f"\nor use other scores with score.name={' | '.join(others)}" if others else ""))
    info = OmegaConf.load(info_path(scores))
    check_scores(cfg, info, base)

    rows, picked = pq.read_table(scores).to_pylist(), set()
    print(f"{scores}: {len(rows)} scored sources")
    limits = {}
    for key, has_reference in (("with_reference", True), ("without_reference", False)):
        group = [row for row in rows if row["has_reference"] == has_reference]
        if not group or (cfg.require_reference and not has_reference):
            continue
        kept, found = pick([rewards_of(row, cfg.reward.terms) for row in group], cfg.filter)
        picked |= {(group[i]["file"], group[i]["line"]) for i in kept}
        limits[key] = {"scored": len(group), "kept": len(kept), **found}
        print(f"  {key.replace('_', ' a ')}: {len(kept)} of {len(group)} kept"
              + "".join(f", {k.replace('_', ' ')} {v}" for k, v in found.items()))
    if not picked:
        raise ValueError("the filter keeps no source")
    table = pq.read_table(base)
    places = zip(table["file"].to_pylist(), table["line"].to_pylist())
    kept_rows = table.take([i for i, place in enumerate(places) if place in picked]).to_pylist()
    if len(kept_rows) != len(picked):
        raise ValueError(f"{len(picked)} picked sources, but {base} has {len(kept_rows)} of them")
    written = write_parquet(kept_rows, out, {
        "made_by": "rl_egs/launch.sh data filter", "base": base, "scores": scores, "scores_sha256": info.sha256,
        "filter": {"option": options[0], **OmegaConf.to_container(cfg.filter)}, "picked": limits,
        "scored_with": {"checkpoint": cfg.checkpoint, "instruction": cfg.instruction, "reward": dict(cfg.reward.terms)}})
    print(f"{out}: {written['rows']} rows, {written['rows_with_reference']} with a reference\n"
          f"To train on it: train_parquet: {os.path.basename(out)}")


def main(argv):
    if len(argv) == 2 and argv[0] == "score":
        return score(argv[1])
    if len(argv) < 2 or argv[0] != "data":
        sys.exit("usage: python -m hfmt.rl_data data <yaml> [filter=<option> overrides] | score <job folder>")
    try:
        if len(argv) > 2:
            filter_sources(argv[1], argv[2:])
        else:
            convert(argv[1])
    except Exception as e:
        hint = "\nCreate local_setting.sh in its folder (see local_setting.sh.example)" if "HFMT_DATA_ROOT" in str(e) else ""
        sys.exit(f"rl_data: {e}{hint}")


if __name__ == "__main__":
    main(sys.argv[1:])
