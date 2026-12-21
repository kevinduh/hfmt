"""Tests for steps/comet_quality.

Two parts. The first replaces COMET and torch by made-up modules, so it runs anywhere (the CPU
environment, the sandbox): what the step hands the model, where the scores go, the token counts and
the truncation flag against values worked out by hand, half precision, the report sections.

The second is the control with the real model and runs only where ``unbabel-comet`` is installed:
inside the step's environment on the cluster, on a GPU node, with the checkpoint's licence accepted:
    dataset_preprocessing/steps/comet_quality/env/bin/python dataset_preprocessing/steps/comet_quality/test_step.py
It has not run anywhere yet (the sandbox has neither COMET nor a GPU).

Every sentence is made up.
"""

import json
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import filtering, report, store  # noqa: E402
from dataset_preprocessing.core.step import ShardRows, StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MadeUpTokenizer,
    compute_step,
    expect_error,
    load_step_module,
    made_up_modules,
    made_up_pipeline_from_pairs,
    real_module_available,
    real_step_entry,
    reload_with,
    run_tests,
)

step_module = load_step_module("comet_quality")
STEP = "cometkiwi22"  # the entry of the real pipeline yaml that the tests run
MADE_UP_LIMIT = 16  # the made-up model reads 16 tokens


def made_up_score(source: str, target: str) -> float:
    """What the made-up model gives a pair. Not the same when the two sides change places."""
    return len(target) / (len(source) + 2 * len(target))


class MadeUpCometModel:
    """Stands in for a COMET checkpoint: a tokenizer of one token per character, a limit of 16 tokens, and a score
    that depends on which side is ``src`` and which ``mt``. It records what it is asked."""

    def __init__(self, checkpoint_path: str) -> None:
        self.checkpoint_path = checkpoint_path
        self.encoder = types.SimpleNamespace(tokenizer=MadeUpTokenizer(), max_positions=MADE_UP_LIMIT)
        self.predict_calls = []
        self.half_calls = 0

    def half(self):
        self.half_calls += 1
        return self

    def eval(self):
        return self

    def predict(self, samples, batch_size, gpus, progress_bar):
        self.predict_calls.append({"samples": samples, "batch_size": batch_size, "gpus": gpus, "progress_bar": progress_bar})
        return {"scores": [made_up_score(sample["src"], sample["mt"]) for sample in samples], "system_score": 0.0}


def made_up_comet(gpu: bool = False):
    """The made-up ``comet`` and ``torch`` modules, and the list of the models that get loaded while they are in place."""
    loaded = []

    def load_from_checkpoint(path):
        loaded.append(MadeUpCometModel(path))
        return loaded[-1]

    comet = types.SimpleNamespace(download_model=lambda name: f"/made/up/cache/{name}/checkpoints/model.ckpt", load_from_checkpoint=load_from_checkpoint)
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: gpu))
    return made_up_modules(comet=comet, torch=torch), loaded


# (source, target, score, input tokens, truncated). Tokens: the characters of both sides and 4 between and around them.
CASES = [
    # 6 + 3 + 4 = 13 tokens. Score 3 / (6 + 6).
    ("これは本です", "这是书", 3 / 12, 13, False),
    # 5 + 7 + 4 = 16: exactly the limit, nothing is cut. Score 7 / (5 + 14).
    ("あいうえお", "一二三四五六七", 7 / 19, 16, False),
    # 6 + 7 + 4 = 17: one token more than the model reads. Score 7 / (6 + 14).
    ("あいうえおか", "一二三四五六七", 7 / 20, 17, True),
    # An empty source: no score. Its tokens are still counted: 0 + 3 + 4.
    ("", "一二三", float("nan"), 7, False),
    # A target of whitespace only: no score. 1 + 1 + 4 tokens.
    ("あ", " ", float("nan"), 6, False),
    # A long source: 20 + 1 + 4 = 25. Score 1 / (20 + 2).
    ("あ" * 20, "一", 1 / 22, 25, True),
]
PAIRS = [(source, target) for source, target, _, _, _ in CASES]


def test_joined_input_against_hand_computed_values():
    # XLM-R: 4 special tokens around and between the two sides, a limit of 512.
    target = np.array([100, 254, 254, 509, 508, 0, 300])
    source = np.array([100, 254, 255, 0, 0, 0, 300])
    tokens, truncated = step_module.joined_input(target, source, 4, 512)
    assert tokens.tolist() == [204, 512, 513, 513, 512, 4, 604] and tokens.dtype == np.int32
    # 512 tokens fit; 513 do not. A target of 509 tokens is cut even with an empty source (a side alone may have 508).
    assert truncated.tolist() == [False, False, True, True, False, False, True]


def test_scores_tokens_and_truncation_of_every_case():
    context, loaded = made_up_comet()
    pipeline = made_up_pipeline_from_pairs(PAIRS, [real_step_entry(STEP)], shard_size=4)
    with context:
        compute_step(pipeline, STEP)
    table = store.load_table(pipeline, [f"{STEP}.score", f"{STEP}.input_tokens", f"{STEP}.input_truncated"])
    assert sorted(step_module.CometQualityStep.columns) == ["input_tokens", "input_truncated", "score"]
    for position, (_, _, score, tokens, truncated) in enumerate(CASES):
        found = float(table.columns[f"{STEP}.score"][position])
        assert (math.isnan(found) and math.isnan(score)) or abs(found - score) < 1e-6, f"line {position + 1}: score {found}, expected {score}"
        assert int(table.columns[f"{STEP}.input_tokens"][position]) == tokens, f"line {position + 1}"
        assert bool(table.columns[f"{STEP}.input_truncated"][position]) == truncated, f"line {position + 1}"
    assert table.present[f"{STEP}.score"].all()  # a row without text has a value that is not a number, so it is not computed again
    assert table.columns[f"{STEP}.score"].dtype == "float32" and table.columns[f"{STEP}.input_truncated"].dtype == bool

    # What the model was asked. The checkpoint of the yaml entry is loaded once for the two shards of the task.
    (model,) = loaded
    assert model.checkpoint_path == "/made/up/cache/Unbabel/wmt22-cometkiwi-da/checkpoints/model.ckpt"
    first, second = model.predict_calls  # one predict call per shard
    # The source goes in as src and the target as mt; the rows without text are not sent.
    assert first["samples"] == [{"src": source, "mt": target} for source, target in PAIRS[:3]]
    assert second["samples"] == [{"src": "あ" * 20, "mt": "一"}]
    assert first["batch_size"] == 64 and first["gpus"] == 0 and first["progress_bar"] is False
    assert model.half_calls == 0  # no GPU: 32-bit floats whatever the setting


def test_a_shard_without_any_text_is_not_sent_to_the_model():
    context, loaded = made_up_comet()
    pipeline = made_up_pipeline_from_pairs([("", "一"), ("あ", "")], [real_step_entry(STEP)])
    with context:
        compute_step(pipeline, STEP)
    table = store.load_table(pipeline, [f"{STEP}.score", f"{STEP}.input_tokens"])
    assert np.isnan(table.columns[f"{STEP}.score"]).all() and table.columns[f"{STEP}.input_tokens"].tolist() == [5, 5]
    assert loaded[0].predict_calls == []


def test_half_precision_only_on_a_gpu_and_only_when_asked():
    def half_calls(gpu, precision):
        context, loaded = made_up_comet(gpu=gpu)
        entry = real_step_entry(STEP)
        entry["precision"] = precision
        pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [entry])
        with context:
            compute_step(pipeline, STEP)
        return loaded[0].half_calls, loaded[0].predict_calls[0]["gpus"]

    assert half_calls(gpu=True, precision="half") == (1, 1)
    assert half_calls(gpu=True, precision="full") == (0, 1)
    assert half_calls(gpu=False, precision="half") == (0, 0)


def test_settings():
    pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [real_step_entry(STEP)])
    step_config = pipeline.step(STEP)
    assert dict(step_config.settings) == {"model": "Unbabel/wmt22-cometkiwi-da", "batch_size": 64, "precision": "half"}
    assert step_config.environment == "comet_quality"  # the step has its own environment.yaml
    # The checkpoint and the precision make the values; the batch size does not.
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(precision="full")).step(STEP).fingerprint != step_config.fingerprint
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(model="Unbabel/XCOMET-XL")).step(STEP).fingerprint != step_config.fingerprint
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(batch_size=8)).step(STEP).fingerprint == step_config.fingerprint
    # A precision the step does not know stops the launch.
    unknown = reload_with(pipeline, lambda raw: raw["steps"][0].update(precision="double"))
    expect_error(StepError, lambda: load_step(unknown.step(STEP), unknown).check_compute(), "precision must be 'half' or 'full'", "double")
    load_step(pipeline.step(STEP), pipeline).check_compute()


def test_report_sections():
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    lengths = {"name": "length_statistics", "type": "length_statistics", "input": "all", "slurm": cpu}
    context, _ = made_up_comet()
    # A filter of the test's own: the yaml's entry of the step need not have one.
    upper_half = {"input": "all", "keep": [{"column": "score", "drop_bottom_fraction": 0.5}]}
    scored = dict(real_step_entry(STEP), filters={"upper_half": upper_half})
    pipeline = made_up_pipeline_from_pairs(PAIRS, [lengths, scored], shard_size=4)  # length bands: up to 10, 11 to 20, over 20
    compute_step(pipeline, "length_statistics")
    with context:
        compute_step(pipeline, STEP)
    # The filter drops the lower half. Four rows have a score: 0.045 (line 6), 0.25 (1), 0.35 (3), 0.368 (2).
    # Half of 4 is 2 rows: the threshold is 0.35, and lines 2 and 3 are kept.
    assert filtering.run_filter(pipeline, STEP, "upper_half").rows_kept == 2
    out_dir = report.write_report(pipeline)
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        added = json.load(handle)["additions"][STEP]
    assert list(added) == [
        f"{STEP}.score by length",
        f"Rank correlation (Spearman) of {STEP}.score with length",
        f"Lengths of what the filter {STEP}/upper_half keeps",
        f"Thresholds on {STEP}.score and the length of what they keep",
        f"{STEP}: pairs longer than the model's input",
    ]
    # The four scored rows by source length: lines 1 2 3 have 6, 5 and 6 characters, line 6 has 20.
    by_source = added[f"{STEP}.score by length"]["by_source_characters"]
    assert [band["rows"] for band in by_source] == [3, 1, 0] and abs(by_source[0]["median"] - 0.35) < 1e-6
    # Longer than the input: lines 3 and 6 of the six rows. By source length: up to 10 characters are lines 1 to 5
    # (line 3 is cut), 11 to 20 is line 6 (cut).
    truncated = added[f"{STEP}: pairs longer than the model's input"]
    assert truncated["per_dataset"]["all datasets"] == {"rows": 6, "true": 2, "share": 2 / 6}
    assert [(band["rows"], band["true"]) for band in truncated["by_source_characters"]] == [(5, 1), (1, 1), (0, 0)]
    with open(os.path.join(out_dir, "sections.json"), encoding="utf-8") as handle:
        sections = json.load(handle)[STEP]
    assert [section["title"] for section in sections] == list(added)
    assert sections[0]["html"].count("<img ") == 2 and ">longer than the input</th>" in sections[4]["html"]


# ----------------------------------------------------------------------------------------------
# The control with the real model (cluster, inside the step's environment)
# ----------------------------------------------------------------------------------------------

CORRECT = [
    ("今日は天気がいいので、公園へ散歩に行きました。", "今天天气很好，所以我去公园散步了。"),
    ("この本はとても面白かったです。", "这本书非常有意思。"),
    ("駅までどのくらいかかりますか。", "到车站需要多长时间？"),
    ("彼女は毎朝六時に起きて、朝ごはんを作ります。", "她每天早上六点起床做早饭。"),
    ("会議は来週の月曜日に延期されました。", "会议推迟到下周一了。"),
    ("この料理には塩を少し入れてください。", "请在这道菜里放一点盐。"),
    ("新しい図書館は駅の近くにあります。", "新的图书馆在车站附近。"),
    ("昨日の夜は雨が強く降っていました。", "昨天晚上雨下得很大。"),
]
# Every source with the target of another pair: the two sides say different things.
MISMATCHED = [(source, CORRECT[(position + 3) % len(CORRECT)][1]) for position, (source, _) in enumerate(CORRECT)]


def test_control_with_the_real_model():
    if not real_module_available("comet"):
        print("skipped: the control with the real model needs unbabel-comet (the step's environment on the cluster)")
        return
    import torch

    pairs = CORRECT + MISMATCHED
    pipeline = made_up_pipeline_from_pairs(pairs, [real_step_entry(STEP)], shard_size=len(pairs))
    compute_step(pipeline, STEP)
    scores = store.load_table(pipeline, [f"{STEP}.score"]).columns[f"{STEP}.score"]
    correct, mismatched = scores[: len(CORRECT)], scores[len(CORRECT):]
    print(f"control: correct pairs score {correct.mean():.3f} on average, mismatched ones {mismatched.mean():.3f}")
    assert correct.mean() > mismatched.mean() + 0.05, (correct.tolist(), mismatched.tolist())
    assert int((correct > mismatched).sum()) >= len(CORRECT) - 1, (correct.tolist(), mismatched.tolist())

    # input_truncated against the input COMET itself builds: the step says "cut" exactly when COMET's input is
    # shorter than the pair, and its token count is the length of COMET's input when nothing is cut.
    step = load_step(pipeline.step(STEP), pipeline)
    model = step.model()
    cut = []
    for repeats in (1, 5, 20, 30, 34, 36, 38, 40, 42, 44, 46, 50, 60, 80, 150):
        source, target = "これは作り物の長い文です。" * repeats, "这是一个编造的句子。"
        tokens, truncated = step.input_lengths(ShardRows(shard=0, keys=np.arange(1), source=[source], target=[target]))
        (inputs,) = model.prepare_for_inference([{"src": source, "mt": target}])
        comet_length = int(inputs["attention_mask"].sum())
        assert bool(truncated[0]) == (int(tokens[0]) > comet_length), (repeats, int(tokens[0]), comet_length)
        assert bool(truncated[0]) or int(tokens[0]) == comet_length, (repeats, int(tokens[0]), comet_length)
        cut.append(bool(truncated[0]))
    assert cut[0] is False and cut[-1] is True  # a short pair is not cut, a very long one is
    print(f"control: the model reads {int(model.encoder.max_positions)} tokens; the made-up pair is cut from {cut.index(True) + 1} of {len(cut)} lengths on")

    # Half precision against full precision (only on a GPU; on a CPU both are 32-bit).
    if not torch.cuda.is_available():
        print("skipped: half against full precision needs a GPU")
        return
    full = made_up_pipeline_from_pairs(pairs, [dict(real_step_entry(STEP), precision="full")], shard_size=len(pairs))
    compute_step(full, STEP)
    full_scores = store.load_table(full, [f"{STEP}.score"]).columns[f"{STEP}.score"]
    largest = float(np.abs(full_scores - scores).max())
    print(f"control: half against full precision, largest difference of a score: {largest:.5f}")
    assert largest < 0.005, largest


if __name__ == "__main__":
    run_tests(globals())
