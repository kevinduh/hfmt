"""Tests for steps/labse_similarity (features/17_dataset_preprocessing, todo O).

Two parts. The first replaces sentence-transformers and torch by made-up modules, so it runs
anywhere: the cosine and the truncation flag against values worked out by hand, what the encoder
is asked, the report sections.

The second is the control with the real model and runs only where ``sentence-transformers`` is
installed: inside the step's environment on the cluster:
    dataset_preprocessing/steps/labse_similarity/env/bin/python dataset_preprocessing/steps/labse_similarity/test_step.py
It has not run anywhere yet (the sandbox has no torch).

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
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MadeUpTokenizer,
    compute_step,
    load_step_module,
    made_up_modules,
    made_up_pipeline_from_pairs,
    real_module_available,
    real_step_entry,
    reload_with,
    run_tests,
)

step_module = load_step_module("labse_similarity")
STEP = "labse_similarity"
MADE_UP_LIMIT = 8  # the made-up encoder reads 8 tokens per side, the 2 around the text included


def made_up_vector(text: str):
    """What the made-up encoder makes of a text: how often it holds あ or 一, and how often い or 二."""
    return [text.count("あ") + text.count("一"), text.count("い") + text.count("二")]


class MadeUpEncoder:
    """Stands in for ``SentenceTransformer``: a tokenizer of one token per character and a limit of 8 tokens.
    It records what it is asked."""

    def __init__(self, name: str, device: str) -> None:
        self.name, self.device = name, device
        self.tokenizer = MadeUpTokenizer()
        self.max_seq_length = MADE_UP_LIMIT
        self.encode_calls = []

    def encode(self, sentences, batch_size, convert_to_numpy, normalize_embeddings, show_progress_bar):
        self.encode_calls.append({"sentences": list(sentences), "batch_size": batch_size, "show_progress_bar": show_progress_bar})
        assert convert_to_numpy is True
        vectors = np.array([made_up_vector(sentence) for sentence in sentences], dtype=np.float32)
        if normalize_embeddings:
            with np.errstate(invalid="ignore", divide="ignore"):
                vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors


def made_up_sentence_transformers(gpu: bool = False):
    """The made-up ``sentence_transformers`` and ``torch`` modules, and the encoders that get loaded while they are in place."""
    loaded = []

    def sentence_transformer(name, device):
        loaded.append(MadeUpEncoder(name, device))
        return loaded[-1]

    library = types.SimpleNamespace(SentenceTransformer=sentence_transformer)
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: gpu))
    return made_up_modules(sentence_transformers=library, torch=torch), loaded


# (source, target, cosine, truncated). A side is cut when its characters and the 2 tokens around them are more than 8.
CASES = [
    # (2, 1) with (1, 1): 3 / (sqrt(5) * sqrt(2)).
    ("ああい", "一二", 3 / math.sqrt(10), False),
    # (1, 0) with (2, 0): the same direction.
    ("あ", "一一", 1.0, False),
    # (1, 0) with (0, 1): a right angle.
    ("あ", "二", 0.0, False),
    # An empty source: no cosine.
    ("", "一", float("nan"), False),
    # A source of 7 characters: 9 tokens, one more than the encoder reads. (4, 3) with (1, 0): 4 / 5.
    ("あいあいあいあ", "一", 0.8, True),
    # A source of 6 characters: 8 tokens, exactly the limit. (3, 3) with (0, 1): 3 / sqrt(18).
    ("あいあいあい", "二", 3 / math.sqrt(18), False),
    # A target of 7 characters: cut. (0, 1) with (0, 7): the same direction.
    ("い", "二二二二二二二", 1.0, True),
    # A source the made-up encoder turns into (0, 0): a vector without a direction has no cosine.
    ("う", "一", float("nan"), False),
]
PAIRS = [(source, target) for source, target, _, _ in CASES]


def test_cosine_and_truncation_of_every_case():
    context, loaded = made_up_sentence_transformers()
    pipeline = made_up_pipeline_from_pairs(PAIRS, [real_step_entry(STEP)], shard_size=4)
    with context:
        compute_step(pipeline, STEP)
    table = store.load_table(pipeline, [f"{STEP}.cosine", f"{STEP}.input_truncated"])
    assert sorted(step_module.LabseSimilarityStep.columns) == ["cosine", "input_truncated"]
    for position, (_, _, cosine, truncated) in enumerate(CASES):
        found = float(table.columns[f"{STEP}.cosine"][position])
        assert (math.isnan(found) and math.isnan(cosine)) or abs(found - cosine) < 1e-6, f"line {position + 1}: cosine {found}, expected {cosine}"
        assert bool(table.columns[f"{STEP}.input_truncated"][position]) == truncated, f"line {position + 1}"
    assert table.present[f"{STEP}.cosine"].all() and table.columns[f"{STEP}.cosine"].dtype == "float32"

    # What the encoder was asked: the checkpoint of the yaml entry, loaded once; per shard the sources, then the
    # targets, of the rows with text on both sides.
    (encoder,) = loaded
    assert encoder.name == "sentence-transformers/LaBSE" and encoder.device == "cpu"
    assert [call["sentences"] for call in encoder.encode_calls] == [
        ["ああい", "あ", "あ"], ["一二", "一一", "二"],  # shard 0 without its fourth line
        ["あいあいあいあ", "あいあいあい", "い", "う"], ["一", "二", "二二二二二二二", "一"],
    ]
    assert all(call["batch_size"] == 256 and call["show_progress_bar"] is False for call in encoder.encode_calls)


def test_the_encoder_goes_to_the_gpu_when_there_is_one():
    context, loaded = made_up_sentence_transformers(gpu=True)
    pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [real_step_entry(STEP)])
    with context:
        compute_step(pipeline, STEP)
    assert loaded[0].device == "cuda"


def test_settings():
    pipeline = made_up_pipeline_from_pairs(PAIRS[:1], [real_step_entry(STEP)])
    step_config = pipeline.step(STEP)
    assert dict(step_config.settings) == {"model": "sentence-transformers/LaBSE", "batch_size": 256}
    assert step_config.environment == "labse_similarity" and not step_config.filters  # no default threshold
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(model="made-up/encoder")).step(STEP).fingerprint != step_config.fingerprint
    assert reload_with(pipeline, lambda raw: raw["steps"][0].update(batch_size=8)).step(STEP).fingerprint == step_config.fingerprint


def test_report_sections():
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    lengths = {"name": "length_statistics", "type": "length_statistics", "input": "all", "slurm": cpu}
    context, _ = made_up_sentence_transformers()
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
        f"{STEP}: pairs with a side longer than the model's input",
    ]
    # Six rows have a cosine (not lines 4 and 8); all sources have up to 10 characters.
    assert [band["rows"] for band in added[f"{STEP}.cosine by length"]["by_source_characters"]] == [6, 0, 0]
    # Lines 5 and 7 of the eight rows have a side that is cut.
    assert added[f"{STEP}: pairs with a side longer than the model's input"]["per_dataset"]["all datasets"] == {"rows": 8, "true": 2, "share": 0.25}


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
LONG = ("これは作り物の長い文です。" * 60, "这是一个编造的句子。")  # a source far beyond 256 tokens


def test_control_with_the_real_model():
    if not real_module_available("sentence_transformers"):
        print("skipped: the control with the real model needs sentence-transformers (the step's environment on the cluster)")
        return
    pairs = CORRECT + MISMATCHED + [LONG]
    pipeline = made_up_pipeline_from_pairs(pairs, [real_step_entry(STEP)], shard_size=len(pairs))
    compute_step(pipeline, STEP)
    table = store.load_table(pipeline, [f"{STEP}.cosine", f"{STEP}.input_truncated"])
    cosines = table.columns[f"{STEP}.cosine"]
    correct, mismatched = cosines[: len(CORRECT)], cosines[len(CORRECT): 2 * len(CORRECT)]
    print(f"control: correct pairs have a cosine of {correct.mean():.3f} on average, mismatched ones {mismatched.mean():.3f}")
    assert correct.min() > mismatched.max(), (correct.tolist(), mismatched.tolist())
    # Only the made-up long line is longer than the model's input.
    assert table.columns[f"{STEP}.input_truncated"].tolist() == [False] * (2 * len(CORRECT)) + [True]


if __name__ == "__main__":
    run_tests(globals())
