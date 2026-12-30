"""RL data as parquet files, shared by many runs (feature 19_verl_setup).

    python -m hfmt.rl_data <experiment or dataset yaml>          (rl_egs/launch.sh data; login node, no GPU)

Reads the text files of ``data.train`` and ``data.dev`` and writes, next to the dataset yaml and named after it,
``<dataset>.base.parquet`` and ``<dataset>.dev.parquet``, each with an ``.info.yaml`` that says how it was made.

One row per source line: ``source``, ``reference`` (null if there is none), and where it came from: ``file`` (index in
the yaml's src list) and ``line`` (from 1). There is no prompt in it: hfmt/rl_trainer.py builds that from the
experiment's instruction when verl loads the file, so one file serves every instruction, checkpoint and reward.

The files hold dataset text: they stay on this machine and out of git. What is printed is counts only.
"""

import hashlib
import os
import sys
from datetime import datetime

from omegaconf import OmegaConf

from hfmt.rl_config import RLDataConfig

COLUMNS = ("source", "reference", "file", "line")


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


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: bash rl_egs/launch.sh data <experiment or dataset yaml>   (no overrides: the files are named after the yaml)")
    try:
        convert(sys.argv[1])
    except Exception as e:
        hint = "\nCreate local_setting.sh in its folder (see local_setting.sh.example)" if "HFMT_DATA_ROOT" in str(e) else ""
        sys.exit(f"rl_data: {e}{hint}")
