"""Tests for hfmt/rl_data.py (feature 19_verl_setup), on made-up text. Run standalone in a core environment:
    HFMT_ROOT=$(pwd) python hfmt/test_rl_data.py
"""

import contextlib
import io
import os
import sys
import tempfile

import pyarrow.parquet as pq
from omegaconf import OmegaConf

ROOT = os.environ.setdefault("HFMT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from hfmt import rl_data  # noqa: E402


def dataset(train_trg="[a.en, null]", **files):
    """A folder with a dataset yaml and text files: a.fr/a.en (5 lines, some blank), b.fr (2 lines), dev.fr/dev.en."""
    folder = tempfile.mkdtemp()
    texts = {"a.fr": "un\ndeux\n\nquatre\ncinq\n", "a.en": "one\n\nthree\nfour\n  \n", "b.fr": "six\nsept\n",
             "dev.fr": "huit\nneuf\n", "dev.en": "eight\nnine\n", **{k.replace("_", "."): v for k, v in files.items()}}
    for name, text in texts.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="") as f:
            f.write(text)
    path = os.path.join(folder, "dataset.yaml")
    with open(path, "w") as f:
        f.write("# @package data\ndata_root: ${oc.env:RL_TEST_ROOT}\n"
                "train:\n  src: [a.fr, b.fr]\n  trg: " + train_trg + "\ndev:\n  src: [dev.fr]\n  trg: [dev.en]\n")
    text = open(path).read()
    for name in texts:
        text = text.replace(name, '"${data.data_root}/' + name + '"')
    with open(path, "w") as f:
        f.write(text)
    os.environ["RL_TEST_ROOT"] = folder
    return path


def convert(path):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rl_data.convert(path)
    return out.getvalue()


def rows(path, name):
    return pq.read_table(path.replace(".yaml", f".{name}.parquet")).to_pylist()


def refused(message, path):
    before = sorted(os.listdir(os.path.dirname(path)))
    try:
        convert(path)
    except Exception as e:
        assert message in str(e), f"expected {message!r} in: {e}"
        assert sorted(os.listdir(os.path.dirname(path))) == before, "wrote something"
        return
    raise AssertionError("not refused")


def test_rows_and_counts():
    path = dataset()
    printed = convert(path)
    r = lambda source, reference, file, line: {"source": source, "reference": reference, "file": file, "line": line}
    assert rows(path, "base") == [r("un", "one", 0, 1), r("deux", None, 0, 2), r("quatre", "four", 0, 4),
                                  r("cinq", None, 0, 5), r("six", None, 1, 1), r("sept", None, 1, 2)]
    assert rows(path, "dev") == [r("huit", "eight", 0, 1), r("neuf", "nine", 0, 2)]
    info = OmegaConf.load(path.replace(".yaml", ".base.info.yaml"))
    assert (info.rows, info.rows_with_reference) == (6, 2)
    assert [(i.lines, i.dropped_blank_source, i.without_reference) for i in info.inputs] == [(5, 1, 2), (2, 0, 2)]
    assert info.sha256 == rl_data.sha256(path.replace(".yaml", ".base.parquet"))
    assert rl_data.count_references(path.replace(".yaml", ".base.parquet")) == (6, 2)
    assert "6 rows, 2 with a reference (1 lines without a source dropped)" in printed
    for word in ("quatre", "four", "huit"):                               # counts only, no text
        assert word not in printed and word not in OmegaConf.to_yaml(info)


def test_all_or_no_references():
    path = dataset(b_en="six\nseven\n", a_en="1\n2\n3\n4\n5\n", train_trg="[a.en, b.en]")
    convert(path)
    assert rl_data.count_references(path.replace(".yaml", ".base.parquet")) == (6, 6)
    path = dataset(train_trg="[null, null]")
    convert(path)
    assert rl_data.count_references(path.replace(".yaml", ".base.parquet")) == (6, 0)


def test_lines_end_at_newlines_only():
    # A line separator, a form feed or a lone carriage return inside a sentence must not shift the alignment.
    path = dataset(a_fr="x\u2028y\nz\x0cw\nu\rv\r\nd\ne", a_en="1\n2\n3\n4\n5")
    convert(path)
    assert [(r["source"], r["reference"]) for r in rows(path, "base")[:5]] == \
        [("x\u2028y", "1"), ("z\x0cw", "2"), ("u\rv", "3"), ("d", "4"), ("e", "5")]


def test_a_second_run_changes_nothing():
    path = dataset()
    convert(path)
    folder = os.path.dirname(path)
    before = {n: (os.stat(os.path.join(folder, n)).st_mtime_ns, rl_data.sha256(os.path.join(folder, n))) for n in os.listdir(folder)}
    refused("already made", path)
    assert before == {n: (os.stat(os.path.join(folder, n)).st_mtime_ns, rl_data.sha256(os.path.join(folder, n)))
                      for n in os.listdir(folder)}
    # Deleted and made again: the same file.
    os.remove(path.replace(".yaml", ".base.parquet"))
    refused("already made", path)                                        # dev still there
    os.remove(path.replace(".yaml", ".dev.parquet"))
    convert(path)
    assert rl_data.sha256(path.replace(".yaml", ".base.parquet")) == before["dataset.base.parquet"][1]


def test_refusals():
    refused("has 5 lines, but", dataset(a_en="one\ntwo\n"))
    refused("data.dev has no rows", dataset(dev_fr="\n \n"))
    refused("No such file", dataset(train_trg="[a.en, missing.en]"))
    refused("1 entries for 2", dataset(train_trg="[a.en]"))
    path = dataset()
    os.rename(path, path.replace("dataset.yaml", "data.set.yaml"))
    refused("another dot", path.replace("dataset.yaml", "data.set.yaml"))


def test_an_experiment_names_its_dataset():
    path = dataset()
    folder = os.path.dirname(path)
    os.rename(path, os.path.join(folder, "tweets.yaml"))
    os.makedirs(os.path.join(folder, "pair"))
    for exp, entry in (("rl_a.yaml", "tweets"), ("pair/rl_b.yaml", "../tweets")):
        with open(os.path.join(folder, exp), "w") as f:
            f.write(f"defaults: [config, {entry}, override algo: grpo, _self_]\nrun_name: x\n")
    convert(os.path.join(folder, "rl_a.yaml"))
    assert {"tweets.base.parquet", "tweets.dev.parquet"} <= set(os.listdir(folder))
    refused("already made", os.path.join(folder, "pair/rl_b.yaml"))      # the same shared dataset
    with open(os.path.join(folder, "rl_c.yaml"), "w") as f:
        f.write("defaults: [config, _self_]\n")
    refused("must name one dataset yaml", os.path.join(folder, "rl_c.yaml"))


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f"PASS {name}")
        except BaseException as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
