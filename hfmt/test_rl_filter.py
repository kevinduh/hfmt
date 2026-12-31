"""Tests for the difficulty filter (feature 19_verl_setup): scoring and filtering in hfmt/rl_data.py, on made-up text, with stand-ins
for vLLM and the tokenizer. Run standalone in a core environment:
    HFMT_ROOT=$(pwd) python hfmt/test_rl_data.py
The real models are tested on the cluster: features/19_verl_setup/check_filter.sh.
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
from hfmt import grid, rl_data, rl_grid  # noqa: E402
from hfmt.rl_config import register_configs  # noqa: E402
from hfmt.rl_data import info_path, sha256, write_parquet, write_table  # noqa: E402

grid.ENVS_DIR = tempfile.mkdtemp()
os.makedirs(f"{grid.ENVS_DIR}/hfmt-verl-0.10")
open(f"{grid.ENVS_DIR}/hfmt-verl-0.10/.complete", "w").close()
WORDS = "zero one two three four five six seven eight nine".split()


def experiment(rows, extra=""):
    """A folder with dataset.yaml, its base and dev files (``rows``: (source, reference)), and an experiment ``exp``."""
    folder = tempfile.mkdtemp()
    with open(f"{folder}/dataset.yaml", "w") as f:
        f.write("# @package data\ntrain: {src: [a], trg: [b]}\ndev: {src: [a], trg: [b]}\n")
    rows = [{"source": s, "reference": r, "file": 0, "line": i} for i, (s, r) in enumerate(rows, 1)]
    write_parquet(rows, f"{folder}/dataset.base.parquet", {})
    write_parquet(rows[:2], f"{folder}/dataset.dev.parquet", {})
    with open(f"{folder}/exp.yaml", "w") as f:
        f.write("defaults: [config, dataset, _self_]\nrun_name: exp\ncheckpoint: some/model\ninstruction: Translate\n"
                "train_parquet: dataset.medium.parquet\ndev_parquet: dataset.dev.parquet\ntrain: {sources_per_step: 2, "
                "sources_per_update: 1}\nwandb: {enabled: false}\n" + extra)
    return folder


def quietly(function, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        function(*args, **kwargs)
    return out.getvalue(), err.getvalue()


def refused(message, function, *args, **kwargs):
    try:
        quietly(function, *args, **kwargs)
    except (Exception, SystemExit) as e:
        assert message in str(e), f"expected {message!r} in: {e}"
        return
    raise AssertionError("not refused")


# ---- the filter ----

def test_pick_by_hand():
    chosen = OmegaConf.create({"keep_spread": 0.5, "drop_hardest": 0.2, "drop_easiest": 0.2})
    # Ten sources: 0-4 vary (means .5 .1 .9 .4 .6), 5-9 don't, though their means are as different.
    varied = [[m - .1, m + .1] for m in (.5, .1, .9, .4, .6)]
    flat = [[m - .01, m + .01] for m in (.5, .1, .9, .4, .6)]
    kept, limits = rl_data.pick(varied + flat, chosen)
    assert kept == [0, 3, 4]                             # half of 10, without 1 of 5 at each end
    assert limits == {"smallest_spread": 0.1, "smallest_mean": 0.4, "largest_mean": 0.6}
    assert rl_data.pick(flat + varied, chosen)[0] == [5, 8, 9]
    everything = OmegaConf.create({"keep_spread": 1.0, "drop_hardest": 0.0, "drop_easiest": 0.0})
    assert rl_data.pick(varied, everything)[0] == [0, 1, 2, 3, 4]
    medium = OmegaConf.load(f"{ROOT}/rl_conf/filter/medium.yaml")
    assert len(rl_data.pick([[i / 7 % 1, i / 3 % 1] for i in range(1000)], medium)[0]) == 400
    strict = OmegaConf.load(f"{ROOT}/rl_conf/filter/strict.yaml")
    assert len(rl_data.pick([[i / 7 % 1, i / 3 % 1] for i in range(1000)], strict)[0]) == 160


def test_rewards_with_other_weights():
    row = {"file": 0, "line": 1, "has_reference": True, "reward": [9, 9], "term_sentence_bleu": [.2, .8], "term_cometkiwi": [.6, .4],
           "check_copied": [0, 1], "check_wrong_language": None}
    near = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b))
    assert near(rl_data.rewards_of(row, {"sentence_bleu": .5, "cometkiwi": .5}), [.4, 0])
    assert near(rl_data.rewards_of(row, {"sentence_bleu": 1, "cometkiwi": 0}), [.2, 0])
    no_reference = {**row, "term_sentence_bleu": None}
    assert near(rl_data.rewards_of(no_reference, {"sentence_bleu": .5, "cometkiwi": .5}), [.6, 0])
    refused("has no value", rl_data.rewards_of, no_reference, {"sentence_bleu": 1, "cometkiwi": 0})


def write_scores(folder, rewards, references, name="exp"):
    """Scores as rl_data.score writes them, sources 1, 2, ... of the base file."""
    rows = [{"file": 0, "line": i, "has_reference": has, "reward": r, "term_sentence_bleu": r if has else None,
             "term_length_ratio": None} for i, (r, has) in enumerate(zip(rewards, references), 1)]
    base = f"{folder}/dataset.base.parquet"
    path = f"{folder}/dataset.scores.{name}.parquet"
    write_table(rl_data._table(rows, list(rows[0])[:5]), path, {
        "checkpoint": "some/model", "instruction": "Translate", "base_sha256": sha256(base), "seed": 42,
        "reward": {"terms": {"sentence_bleu": 1.0}, "max_source_copy": None, "target_language": None},
        "rollout": OmegaConf.to_container(OmegaConf.load(f"{ROOT}/rl_conf/config.yaml").rollout)})
    return path


def test_filtered_file():
    folder = experiment([(f"source {i}", f"reference {i}") for i in range(1, 13)])
    exp = f"{folder}/exp.yaml"
    refused("launch.sh score", rl_data.filter_sources, exp, ["filter=medium"])
    # Lines 1-10 are scored, 11 and 12 aren't. The odd ones vary.
    write_scores(folder, [[i / 20, i / 20 + (.4 if i % 2 else .01)] for i in range(1, 11)], [True] * 10)
    refused("only together with one filter", rl_data.filter_sources, exp, ["run_name=x"])
    refused("needs the experiment yaml", rl_data.filter_sources, f"{folder}/dataset.yaml", ["filter=medium"])
    refused("can't name a filtered file", rl_data.filter_sources, exp, ["filter=medium", "filter_name=dev"])
    refused("checkpoint some/model, but the experiment has other", rl_data.filter_sources, exp, ["filter=medium", "checkpoint=other"])
    refused("score.name=exp", rl_data.filter_sources, exp, ["filter=medium", "run_name=another"])
    refused("filter.keep_spread=2", rl_data.filter_sources, exp, ["filter=medium", "filter.keep_spread=2"])
    refused("launch.sh data <this yaml> filter=medium", rl_grid.main, [exp])
    before = sorted(os.listdir(folder))
    out, _ = quietly(rl_data.filter_sources, exp, ["filter=medium"])
    assert "4 of 10" not in out and "source " not in out.replace("scored source", "") and "3 of 10 kept" in out, out
    # 5 vary: lines 1 3 5 7 9; 10 % of 5 rounds to 1 at each end.
    path = f"{folder}/dataset.medium.parquet"
    assert pq.read_table(path).to_pylist() == [{"source": f"source {i}", "reference": f"reference {i}", "file": 0, "line": i} for i in (3, 5, 7)]
    assert sorted(set(os.listdir(folder)) - set(before)) == ["dataset.medium.info.yaml", "dataset.medium.parquet"]
    refused("already made", rl_data.filter_sources, exp, ["filter=medium"])
    quietly(rl_data.filter_sources, exp, ["filter=medium", "filter_name=wide", "filter.keep_spread=1", "filter.drop_hardest=0"])
    assert pq.read_table(f"{folder}/dataset.wide.parquet")["line"].to_pylist() == [1, 2, 3, 4, 5, 6, 7, 8, 10]      # 9 has the highest mean
    # Training takes the file, and warns if it was made for something else.
    root = tempfile.mkdtemp()
    assert "was filtered with" not in quietly(rl_grid.main, [exp, f"output_root={root}"])[1]
    err = quietly(rl_grid.main, [exp, f"output_root={root}", "run_name=b", "checkpoint=other/model", "reward=chrf"])[1]
    assert err.count("was filtered with") == 2 and "checkpoint some/model" in err and "reward" in err, err
    refused("filter is only for launch.sh data", rl_grid.main, [exp, f"output_root={root}", "run_name=c", "filter=medium"])
    write_parquet([{"source": "x", "reference": "y", "file": 0, "line": 1}], f"{folder}/dataset.base.parquet", {})
    refused("changed since it was scored", rl_data.filter_sources, exp, ["filter=medium", "filter_name=again"])


def test_rows_with_and_without_references_are_picked_separately():
    folder = experiment([(f"source {i}", f"reference {i}" if i <= 10 else None) for i in range(1, 21)],
                        "reward: {terms: {sentence_bleu: 1.0}}\n")
    # Every source without a reference varies more than any with one, so together they would take all places.
    rewards = [[.5, .5 + i / 100] for i in range(1, 11)] + [[.2, .5 + i / 100] for i in range(1, 11)]
    path = write_scores(folder, rewards, [i <= 10 for i in range(1, 21)])
    info = OmegaConf.load(info_path(path))
    info.reward.terms = {"sentence_bleu": 1.0, "length_ratio": 1.0}
    rows = pq.read_table(path).to_pylist()
    for row in rows:
        row["term_length_ratio"] = row["reward"]
    os.remove(path)
    write_table(rl_data._table(rows, ["file", "line", "has_reference", "reward", "term_sentence_bleu", "term_length_ratio"]), path,
                {k: v for k, v in OmegaConf.to_container(info).items() if k not in ("created", "sources", "sha256")})
    args = f"{folder}/exp.yaml", ["filter=medium", "+reward.terms.length_ratio=1.0", "filter.drop_hardest=0", "filter.drop_easiest=0"]
    quietly(rl_data.filter_sources, *args)
    assert pq.read_table(f"{folder}/dataset.medium.parquet")["line"].to_pylist() == [*range(6, 11), *range(16, 21)]
    quietly(rl_data.filter_sources, args[0], args[1] + ["require_reference=true", "filter_name=ref"])
    assert pq.read_table(f"{folder}/dataset.ref.parquet")["line"].to_pylist() == [*range(6, 11)]


# ---- the scoring ----

class FakeTokenizer:
    """Tokens are characters."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict, enable_thinking):
        assert tokenize and add_generation_prompt and not return_dict and enable_thinking is False
        return [ord(c) for c in messages[0]["content"]]

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(map(chr, tokens))


def fake_vllm(calls, fail_at=None):
    """Sample k of source "N words" is the right translation with k words missing at the end."""
    def generate(prompts, seeds):
        calls.append(len(prompts))
        if fail_at == len(calls):
            raise RuntimeError("cut off")
        out = []
        for prompt in prompts:
            instruction, source = "".join(map(chr, prompt)).split("\n")
            assert instruction == "Translate"
            words = target(int(source.split()[0])).split()
            out.append([[ord(c) for c in " ".join(words[:len(words) - k])] for k in range(4)])
        return out
    return lambda: generate


def target(i):
    return " ".join(WORDS[(i + j) % 10] for j in range(6 + i % 3))


def test_scores_belong_to_their_sources():
    rows = [{"source": f"{i} mots", "reference": target(i) if i % 4 else None, "file": 0, "line": i} for i in range(1, 24)]
    rows[4]["source"] += " long" * 20
    cfg = OmegaConf.create({"instruction": "Translate", "rollout": {"max_prompt_length": 50}, "score": {"samples": 4, "seed": 1},
                            "reward": {"terms": {"sentence_bleu": 1.0, f"{__file__}:words": 0.1}, "target_language": None, "max_source_copy": None}})
    rl_data.PART_SOURCES = 5
    whole, calls = tempfile.mkdtemp(), []
    assert rl_data.score_in_parts(cfg, whole, rows, FakeTokenizer(), fake_vllm(calls)) == 1 and calls == [4, 5, 5, 5, 3]
    read = lambda folder: [row for p in sorted(os.listdir(f"{folder}/parts")) for row in pq.read_table(f"{folder}/parts/{p}").to_pylist()]
    result = read(whole)
    assert [row["line"] for row in result] == [i for i in range(1, 24) if i != 5]
    for row in result:
        n = 6 + row["line"] % 3
        assert row["term_words"] == [n, n - 1, n - 2, n - 3]
        if row["line"] % 4:
            bleu = row["term_sentence_bleu"]
            assert row["has_reference"] and bleu[0] > .999 and bleu == sorted(bleu, reverse=True) and bleu[3] < .8
            assert all(abs(r - b - w / 10) < 1e-9 for r, b, w in zip(row["reward"], bleu, row["term_words"]))
        else:
            assert not row["has_reference"] and row["term_sentence_bleu"] is None and row["check_copied"] is None
    text = "\n".join(rl_data.describe(rl_data._table(result, list(result[0]))))
    assert "17 sources with a reference, 4 translations each" in text and "5 sources without a reference" in text and "mots" not in text

    # Cut off in the third part: the parts before it aren't done again, and the result is the same.
    cut = tempfile.mkdtemp()
    refused("cut off", rl_data.score_in_parts, cfg, cut, rows, FakeTokenizer(), fake_vllm([], fail_at=3))
    calls = []
    assert rl_data.score_in_parts(cfg, cut, rows, FakeTokenizer(), fake_vllm(calls)) == 1 and calls == [5, 5, 3]
    assert read(cut) == result
    never = lambda: (_ for _ in ()).throw(AssertionError("loaded vLLM for nothing"))
    rl_data.score_in_parts(cfg, cut, rows, FakeTokenizer(), never)


def words(source, hypothesis, reference=None):
    """A reward term that needs no reference."""
    return len(hypothesis.split())


words.needs_reference = False


def test_random_subset():
    folder = experiment([(f"source {i}", "x" if i % 2 else None) for i in range(1, 101)])
    lines = lambda *args: [row["line"] for row in rl_data.select_sources(f"{folder}/dataset.base.parquet", *args)]
    first = lines(False, 30, 1)
    assert first == lines(False, 30, 1) and len(set(first)) == 30 and first != sorted(first)
    assert first != lines(False, 30, 2)
    assert all(i % 2 for i in lines(True, 30, 1)) and len(lines(True, None, 1)) == 50 and len(lines(False, 1000, 1)) == 100


def test_score_launch():
    folder = experiment([(f"source {i}", f"reference {i}") for i in range(1, 13)])
    exp, root = f"{folder}/exp.yaml", tempfile.mkdtemp()
    launch = lambda *args: quietly(rl_grid.main, [exp, f"output_root={root}", *args], kind="score")
    out, err = launch()                                   # train_parquet, which doesn't exist, isn't needed
    job = f"{root}/scores/exp"
    saved = OmegaConf.load(f"{job}/rl_run_config.yaml")
    assert f"JOBS=({job})" in out and saved.train_parquet == f"{folder}/dataset.base.parquet"
    assert (saved.score.name, saved.score.samples, saved.score.max_sources) == ("exp", 8, 100000) and "dataset.scores.exp.parquet" in err
    assert "continuing" in launch("slurm.time=1:00:00")[1]
    refused("made with another score", launch, "score.seed=1")
    refused("made with another reward", launch, "reward=chrf")
    refused("not a grid", launch, "train.learning_rate=1e-5,1e-6")
    refused("use letters, digits", launch, "score.name=a.b")
    refused("needs at least 2", launch, "score.samples=1")
    refused("takes an experiment yaml", rl_grid.main, [f"{job}/rl_run_config.yaml"], kind="score")
    assert os.listdir(f"{root}/scores") == ["exp"]
    launch("score.name=second", "score.seed=1")
    write_scores(folder, [[.1, .2]] * 12, [True] * 12)
    refused("exists already", launch)


if __name__ == "__main__":
    register_configs()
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
