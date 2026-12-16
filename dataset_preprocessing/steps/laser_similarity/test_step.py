"""Tests for steps/laser_similarity (features/17_dataset_preprocessing, todo N).

Two parts. The first replaces ``laser_encoders`` by a made-up module, so it runs anywhere: the
cosine against values worked out by hand, what the encoder is asked and how its batches are set,
the report sections.

The second is the control with the real model and runs only where ``laser_encoders`` is installed:
inside the step's environment on the cluster:
    dataset_preprocessing/steps/laser_similarity/env/bin/python dataset_preprocessing/steps/laser_similarity/test_step.py
It has not run anywhere yet (the sandbox has no torch and no fairseq).

Every sentence is made up.
"""

import json
import math
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import report, store  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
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

step_module = load_step_module("laser_similarity")
STEP = "laser_similarity"


def made_up_vector(text: str):
    """What the made-up encoder makes of a text: how often it holds あ or 一, and how often い or 二."""
    return [text.count("あ") + text.count("一"), text.count("い") + text.count("二")]


class MadeUpLaser:
    """Stands in for ``LaserEncoderPipeline``. Like the real one it starts with batches of one sentence; its
    embeddings are not of length 1. It records what it is asked."""

    def __init__(self, laser: str) -> None:
        self.laser = laser
        self.encoder = types.SimpleNamespace(max_tokens=None, max_sentences=1)
        self.encode_calls = []

    def encode_sentences(self, sentences):
        self.encode_calls.append(list(sentences))
        return np.array([made_up_vector(sentence) for sentence in sentences], dtype=np.float32)


def made_up_laser_encoders():
    """The made-up ``laser_encoders`` module, and the encoders that get loaded while it is in place."""
    loaded = []

    def pipeline(laser):
        loaded.append(MadeUpLaser(laser))
        return loaded[-1]

    return made_up_modules(laser_encoders=types.SimpleNamespace(LaserEncoderPipeline=pipeline)), loaded


# (source, target, cosine)
CASES = [
    ("ああい", "一二", 3 / math.sqrt(10)),   # (2, 1) with (1, 1): 3 / (sqrt(5) * sqrt(2))
    ("あ", "一一", 1.0),                     # (1, 0) with (2, 0): the same direction, whatever the lengths
    ("あ", "二", 0.0),                       # (1, 0) with (0, 1): a right angle
    ("", "一", float("nan")),                # an empty source: no cosine
    ("あいあいあいあ", "一", 0.8),           # (4, 3) with (1, 0): 4 / 5
    ("い", " 　", float("nan")),         # a target of whitespace only: no cosine
    ("う", "一", float("nan")),              # (0, 0) has no direction: no cosine
]
PAIRS = [(source, target) for source, target, _ in CASES]


def test_cosine_of_every_case():
    context, loaded = made_up_laser_encoders()
    pipeline = made_up_pipeline_from_pairs(PAIRS, [real_step_entry(STEP)], shard_size=4)
    with context:
        compute_step(pipeline, STEP)
    table = store.load_table(pipeline, [f"{STEP}.cosine"])
    assert list(step_module.LaserSimilarityStep.columns) == ["cosine"]
    for position, (_, _, cosine) in enumerate(CASES):
        found = float(table.columns[f"{STEP}.cosine"][position])
        assert (math.isnan(found) and math.isnan(cosine)) or abs(found - cosine) < 1e-6, f"line {position + 1}: cosine {found}, expected {cosine}"
    assert table.present[f"{STEP}.cosine"].all() and table.columns[f"{STEP}.cosine"].dtype == "float32"

    # The model of the yaml entry, loaded once; per shard the sources, then the targets, of the rows with text on both sides.
    (encoder,) = loaded
    assert encoder.laser == "laser2"
    assert encoder.encode_calls == [["ああい", "あ", "あ"], ["一二", "一一", "二"], ["あいあいあいあ", "う"], ["一", "一"]]
    # Batches by tokens, not the library's one sentence at a time.
    assert encoder.encoder.max_tokens == 12000 and encoder.encoder.max_sentences is None


def test_settings():
    pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [real_step_entry(STEP)])
    step_config = pipeline.step(STEP)
    assert dict(step_config.settings) == {"model": "laser2", "batch_tokens": 12000}
    assert step_config.environment == "laser_similarity" and not step_config.filters
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(batch_tokens=100)).step(STEP).fingerprint == step_config.fingerprint
    # LASER3 has an encoder per language: the step does not know it, and says so before anything is submitted.
    other = reload_with(pipeline, lambda raw: raw["steps"][0].update(model="laser3"))
    assert other.step(STEP).fingerprint != step_config.fingerprint
    expect_error(StepError, lambda: load_step(other.step(STEP), other).check_compute(), "model must be one of laser2", "laser3")
    load_step(pipeline.step(STEP), pipeline).check_compute()


def test_report_sections():
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    lengths = {"name": "length_statistics", "type": "length_statistics", "input": "all", "slurm": cpu}
    context, _ = made_up_laser_encoders()
    pipeline = made_up_pipeline_from_pairs(PAIRS, [lengths, real_step_entry(STEP)], shard_size=4)
    compute_step(pipeline, "length_statistics")
    with context:
        compute_step(pipeline, STEP)
    out_dir = report.write_report(pipeline)
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        added = json.load(handle)["additions"][STEP]
    assert list(added) == [
        f"{STEP}.cosine by length",
        f"Rank correlation (Spearman) of {STEP}.cosine with length",
        f"Thresholds on {STEP}.cosine and the length of what they keep",
    ]
    # Four rows have a cosine (lines 1 2 3 5): 0.949 1.0 0.0 0.8, all with a source of up to 10 characters.
    (first, second, third) = added[f"{STEP}.cosine by length"]["by_source_characters"]
    assert (first["rows"], second["rows"], third["rows"]) == (4, 0, 0)
    assert abs(first["median"] - (0.8 + 3 / math.sqrt(10)) / 2) < 1e-6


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
    if not real_module_available("laser_encoders"):
        print("skipped: the control with the real model needs laser_encoders (the step's environment on the cluster)")
        return
    pairs = CORRECT + MISMATCHED
    pipeline = made_up_pipeline_from_pairs(pairs, [real_step_entry(STEP)], shard_size=len(pairs))
    compute_step(pipeline, STEP)
    cosines = store.load_table(pipeline, [f"{STEP}.cosine"]).columns[f"{STEP}.cosine"]
    correct, mismatched = cosines[: len(CORRECT)], cosines[len(CORRECT):]
    print(f"control: correct pairs have a cosine of {correct.mean():.3f} on average, mismatched ones {mismatched.mean():.3f}")
    assert correct.mean() > mismatched.mean() + 0.1, (correct.tolist(), mismatched.tolist())
    assert int((correct > mismatched).sum()) >= len(CORRECT) - 1, (correct.tolist(), mismatched.tolist())


if __name__ == "__main__":
    run_tests(globals())
