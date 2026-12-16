"""Tests for core/scoring.py: the helpers shared by the steps that score a pair with a model
(features/17_dataset_preprocessing, todo K, N, O).

Made-up lines and vectors; every expected value is worked out by hand. Standalone script (also runs
under pytest):
    python dataset_preprocessing/core/test_scoring.py
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import scoring  # noqa: E402
from dataset_preprocessing.core.step import ShardRows  # noqa: E402
from dataset_preprocessing.core.testing_support import MadeUpTokenizer, expect_error, run_tests  # noqa: E402


def test_positions_with_text():
    rows = ShardRows(
        shard=0, keys=np.arange(6),
        source=["これは文です", "", "あ", " 　\t", "い", "う"],
        target=["这是句子", "一", "", "二", "　", "三"],
    )
    # Rows 1, 2, 3 and 4 have a side that is empty or whitespace only (an ideographic space counts as whitespace).
    assert scoring.positions_with_text(rows) == [0, 5]
    assert scoring.positions_with_text(ShardRows(shard=0, keys=np.arange(0), source=[], target=[])) == []


def test_scores_of_rows():
    scores = scoring.scores_of_rows(5, [0, 3], [0.25, 0.75])
    assert scores.dtype == np.float32 and scores[0] == 0.25 and scores[3] == 0.75
    assert all(math.isnan(scores[position]) for position in (1, 2, 4))  # a row that was not scored has no value
    assert np.isnan(scoring.scores_of_rows(3, [], [])).all() and scoring.scores_of_rows(0, [], []).size == 0
    expect_error(ValueError, lambda: scoring.scores_of_rows(3, [0, 1], [0.5]), "1 scores for 2 rows")


def test_token_counts():
    tokenizer = MadeUpTokenizer()  # one token per character; two more around a text when asked for
    assert scoring.token_counts(tokenizer, ["あいう", "", "一二三四五"]).tolist() == [3, 0, 5]
    assert scoring.token_counts(tokenizer, ["あいう", "", "一二三四五"], special_tokens=True).tolist() == [5, 2, 7]
    assert scoring.token_counts(tokenizer, []).tolist() == [] and scoring.token_counts(tokenizer, ["あ"]).dtype == np.int32
    # Many lines are tokenised in several calls and come back in their order.
    real_batch, scoring.TOKENIZER_BATCH = scoring.TOKENIZER_BATCH, 4
    try:
        tokenizer = MadeUpTokenizer()
        texts = ["あ" * count for count in range(10)]
        assert scoring.token_counts(tokenizer, texts).tolist() == list(range(10)) and tokenizer.calls == [4, 4, 2]
    finally:
        scoring.TOKENIZER_BATCH = real_batch


def test_paired_cosine():
    source = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [3.0, 4.0], [2.0, 0.0], [0.0, 0.0], [1.0, 2.0]])
    target = np.array([[5.0, 0.0], [0.0, 7.0], [1.0, 0.0], [4.0, 3.0], [-3.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    cosines = scoring.paired_cosine(source, target)
    # The same direction: 1. At a right angle: 0. (1,1) with (1,0): 1 / sqrt(2). (3,4) with (4,3): 24 / 25.
    # Opposite directions: -1. The length of a vector does not matter.
    for found, expected in zip(cosines[:5], [1.0, 0.0, 1 / math.sqrt(2), 0.96, -1.0]):
        assert abs(float(found) - expected) < 1e-6, (found, expected)
    assert math.isnan(cosines[5]) and math.isnan(cosines[6])  # a vector of zeros has no direction
    assert cosines.dtype == np.float32
    assert scoring.paired_cosine(np.zeros((0, 3)), np.zeros((0, 3))).size == 0
    expect_error(ValueError, lambda: scoring.paired_cosine(np.zeros((2, 3)), np.zeros((3, 3))), "source vectors against")


if __name__ == "__main__":
    run_tests(globals())
