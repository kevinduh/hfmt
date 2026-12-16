"""Tests for steps/deduplicate (features/17_dataset_preprocessing, todo G).

Every line is made up and every expected value is worked out by hand in the comments. Run
standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/steps/deduplicate/test_step.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import filtering, report, rows, store  # noqa: E402
from dataset_preprocessing.core.report_engine import StepPage  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    expect_error,
    load_step_module,
    made_up_pipeline_from_pairs,
    real_step_entry,
    reload_with,
    run_tests,
)

step_module = load_step_module("deduplicate")

# Eight made-up pairs, in three shards of three rows. What each is at the three levels of text:
#
#   line  source          normalised      loose        target      normalised   loose
#   1     こんにちは       こんにちは       こんにちは     你好        你好         你好
#   2     こんにちは       こんにちは       こんにちは     你好        你好         你好
#   3     こんにちは       こんにちは       こんにちは     您好        您好         您好
#   4     こんにちは！     こんにちは!      こんにちは     你好        你好         你好
#   5     ＡＢＣ　１２３    abc 123         abc000        abc 123     abc 123      abc000
#   6     abc 123         abc 123         abc000        ABC  123    abc 123      abc000
#   7     abc 456         abc 456         abc000        abc-789     abc-789      abc000
#   8     テスト           テスト           テスト         测试        测试         测试
#
# Line 4 differs from line 1 by a full-width exclamation mark: another text as it is and when normalised (NFKC makes it
# an ordinary one), the same text at the loose level (punctuation goes). Lines 5 and 6 differ in character width, case
# and spacing, which the normalised level ignores. Line 7 differs from them in its digits and a hyphen, which only the
# loose level ignores.
PAIRS = [
    ("こんにちは", "你好"),
    ("こんにちは", "你好"),
    ("こんにちは", "您好"),
    ("こんにちは！", "你好"),
    ("ＡＢＣ　１２３", "abc 123"),
    ("abc 123", "ABC  123"),
    ("abc 456", "abc-789"),
    ("テスト", "测试"),
]
# Per comparison: for every line, how many lines before it have the same text.
EARLIER_COPIES = {
    # Sources as they are: lines 1 2 3 are one text.
    "source_exact": [0, 1, 2, 0, 0, 0, 0, 0],
    # Normalised: lines 5 and 6 are one text as well.
    "source_normalised": [0, 1, 2, 0, 0, 1, 0, 0],
    # Loose: line 4 joins lines 1 2 3, and line 7 joins lines 5 6.
    "source_loose": [0, 1, 2, 3, 0, 1, 2, 0],
    # Targets as they are: lines 1 2 4 are one text.
    "target_exact": [0, 1, 0, 2, 0, 0, 0, 0],
    "target_normalised": [0, 1, 0, 2, 0, 1, 0, 0],
    "target_loose": [0, 1, 0, 2, 0, 1, 2, 0],
    # Pairs as they are: only line 2 repeats one (line 1). Line 3 has another target, line 4 another source.
    "pair_exact": [0, 1, 0, 0, 0, 0, 0, 0],
    "pair_normalised": [0, 1, 0, 0, 0, 1, 0, 0],
    # Loose: line 4 is the pair of lines 1 2; lines 5 6 7 are one pair.
    "pair_loose": [0, 1, 0, 2, 0, 1, 2, 0],
}
# The held-out files: two source lines and two target lines. As they are, only line 8's source is one of them.
# At the loose level 您好！ is 您好, the target of line 3. ＡＢＣ　１２３４ has four digits: abc0000 is no row's source.
HELDOUT_SOURCE = ["テスト", "ＡＢＣ　１２３４"]
HELDOUT_TARGET = ["您好！", "别的"]
EQUALS_HELDOUT = {
    "exact": [False, False, False, False, False, False, False, True],
    "normalised": [False, False, False, False, False, False, False, True],
    "loose": [False, False, True, False, False, False, False, True],
}


def made_up_heldout_dir():
    """A held-out folder with one source file and one target file, named as the real yaml's first file pair."""
    heldout_dir = tempfile.mkdtemp(prefix="heldout_")
    os.makedirs(os.path.join(heldout_dir, "wmt24pp"))
    for name, lines in (("wmt24pp.ja", HELDOUT_SOURCE), ("wmt24pp.zh", HELDOUT_TARGET)):
        with open(os.path.join(heldout_dir, "wmt24pp", name), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join(line + "\n" for line in lines))
    return heldout_dir


def step_entry():
    """The ``deduplicate`` entry of the real pipeline yaml, with the first of its held-out file pairs."""
    entry = real_step_entry("deduplicate")
    entry["heldout_files"] = entry["heldout_files"][:1]
    return entry


def computed_pipeline():
    pipeline = made_up_pipeline_from_pairs(PAIRS, [step_entry()], shard_size=3, heldout_dir=made_up_heldout_dir())
    compute_step(pipeline, "deduplicate")
    return pipeline


def test_text_levels():
    assert step_module.text_levels("こんにちは！") == ("こんにちは！", "こんにちは!", "こんにちは")
    assert step_module.text_levels("ＡＢＣ　１２３") == ("ＡＢＣ　１２３", "abc 123", "abc000")
    assert step_module.text_levels("ABC  123") == ("ABC  123", "abc 123", "abc000")
    assert step_module.text_levels("abc-789") == ("abc-789", "abc-789", "abc000")
    assert step_module.normalised_text("  Ａ １ ") == "a 1" and step_module.loose_text("  Ａ １ ") == "a0"  # no space at the ends, one inside
    # NFKC expands ㈱ to (株) and ① to 1; the loose level then drops the brackets and writes the digit as 0.
    assert step_module.text_levels("㈱テスト①") == ("㈱テスト①", "(株)テスト1", "株テスト0")
    # A number in kanji is not a digit and stays.
    assert step_module.loose_text("三人、3人。") == "三人0人"


def test_hashes_are_the_same_on_every_machine():
    # The first 8 bytes of BLAKE2b over the UTF-8 text, as a whole number. The values were computed once and written here.
    assert step_module.text_hash("こんにちは") == 4625248202159478715
    assert step_module.text_hash("こんにちは\n你好") == 8309202280709489161  # a pair: the source, a line break, the target
    assert step_module.text_hash("abc 123") == 61188657590887884
    assert step_module.text_hash("") == 16476032584258269876
    hashes = step_module.hashes_of_rows(["こんにちは", "ＡＢＣ　１２３"], ["你好", "abc 123"])
    assert sorted(hashes) == sorted(f"{match}_{text}" for match in ("pair", "source", "target") for text in ("exact", "normalised", "loose"))
    assert hashes["source_exact"].dtype == np.uint64 and hashes["source_exact"][0] == 4625248202159478715
    assert hashes["pair_exact"][0] == 8309202280709489161
    assert hashes["source_normalised"][1] == hashes["target_exact"][1] == 61188657590887884  # both are "abc 123"


def test_earlier_copies_of_made_up_hashes():
    counted = step_module.earlier_copies(np.array([7, 3, 7, 7, 3, 9], dtype=np.uint64))
    assert counted.tolist() == [0, 0, 1, 2, 1, 0] and counted.dtype == np.int32
    assert step_module.earlier_copies(np.zeros(0, dtype=np.uint64)).tolist() == []


def test_every_comparison_of_every_line():
    pipeline = computed_pipeline()
    names = [f"{comparison}_earlier_copies" for comparison in EARLIER_COPIES] + [f"equals_heldout_{text}" for text in EQUALS_HELDOUT]
    hash_names = list(EARLIER_COPIES)
    assert sorted(step_module.DeduplicateStep.columns) == sorted(names + hash_names)  # every declared column is checked below
    table = store.load_table(pipeline, [f"deduplicate.{name}" for name in names + hash_names])
    assert len(table) == 8 and table.line.tolist() == list(range(1, 9))
    for comparison, expected in EARLIER_COPIES.items():
        found = table.columns[f"deduplicate.{comparison}_earlier_copies"]
        assert found.tolist() == expected and found.dtype == "int32", f"{comparison}: found {found.tolist()}, expected {expected}"
    for text, expected in EQUALS_HELDOUT.items():
        found = table.columns[f"deduplicate.equals_heldout_{text}"]
        assert found.tolist() == expected and found.dtype == bool, f"held-out, {text}: found {found.tolist()}, expected {expected}"
    # The stored hashes are those of the lines, in the rows' order, across the three shards.
    for comparison, values in step_module.hashes_of_rows([source for source, _ in PAIRS], [target for _, target in PAIRS]).items():
        assert table.columns[f"deduplicate.{comparison}"].tolist() == values.tolist() and table.columns[f"deduplicate.{comparison}"].dtype == np.uint64
    # The hashes stay out of the report page.
    shown = load_step(pipeline.step("deduplicate"), pipeline).report_columns()
    assert sorted(shown) == sorted(f"deduplicate.{name}" for name in names)


def test_a_heldout_line_on_the_target_side_and_an_empty_one():
    heldout_dir = made_up_heldout_dir()
    with open(os.path.join(heldout_dir, "wmt24pp", "wmt24pp.zh"), "a", encoding="utf-8", newline="\n") as handle:
        handle.write("你好\n\n \n")  # the target of lines 1 2 4, an empty line and a line of one space
    pairs = PAIRS + [("", "别的 "), ("空の行", "")]
    pipeline = made_up_pipeline_from_pairs(pairs, [step_entry()], shard_size=3, heldout_dir=heldout_dir)
    compute_step(pipeline, "deduplicate")
    table = store.load_table(pipeline, [f"deduplicate.equals_heldout_{text}" for text in ("exact", "normalised", "loose")])
    # Lines 1 2 4 have a held-out target now, line 8 a held-out source. Line 9's target is 别的 with a space after it:
    # not the held-out line as it is, the same once normalised. The empty held-out lines match no row: not the empty
    # source of line 9, and not the empty target of line 10.
    assert table.columns["deduplicate.equals_heldout_exact"].tolist() == [True, True, False, True, False, False, False, True, False, False]
    assert table.columns["deduplicate.equals_heldout_normalised"].tolist() == [True, True, False, True, False, False, False, True, True, False]
    assert table.columns["deduplicate.equals_heldout_loose"].tolist() == [True, True, True, True, False, False, False, True, True, False]


def test_a_missing_heldout_file_stops_the_launch():
    heldout_dir = made_up_heldout_dir()
    pipeline = made_up_pipeline_from_pairs(PAIRS[:2], [step_entry()], heldout_dir=heldout_dir)
    load_step(pipeline.step("deduplicate"), pipeline).check_compute()  # both files are there
    os.remove(os.path.join(heldout_dir, "wmt24pp", "wmt24pp.zh"))
    expect_error(StepError, lambda: load_step(pipeline.step("deduplicate"), pipeline).check_compute(), "there is no held-out file", "wmt24pp.zh")
    # The real yaml names two file pairs; without a held-out folder in the pipeline yaml the step cannot find any.
    without_folder = made_up_pipeline_from_pairs(PAIRS[:2], [step_entry()])
    expect_error(StepError, lambda: load_step(without_folder.step("deduplicate"), without_folder).check_compute(), "needs 'heldout_dir'")
    # Other held-out files are other values: the stored ones become stale.
    other = reload_with(pipeline, lambda raw: raw["steps"][0].update(heldout_files=[["a.ja", "a.zh"]]))
    assert other.step("deduplicate").fingerprint != pipeline.step("deduplicate").fingerprint


def test_exact_pair_keeps_one_row_of_every_pair_and_no_heldout_line():
    pipeline = computed_pipeline()
    summary = filtering.run_filter(pipeline, "deduplicate", "exact_pair")
    kept = rows.split_row_keys(rows.read_row_list(summary.row_list_path))[1].tolist()
    # Line 2 repeats the pair of line 1; the source of line 8 is a held-out line.
    assert kept == [1, 3, 4, 5, 6, 7] and summary.rows_in == 8
    record = filtering.read_filter_record(store.WorkFolder(pipeline.work_folder), "deduplicate", "exact_pair")
    assert [condition["rows_passing"] for condition in record["resolved"]] == [7, 7]

    # Other comparisons are conditions too. One row of every loose pair, without the loose held-out lines:
    # lines 2 4 6 7 repeat a loose pair, lines 3 and 8 equal a held-out line.
    def add_loose(raw):
        raw["steps"][0]["filters"]["loose_pair"] = {
            "input": "all", "keep": [{"column": "pair_loose_earlier_copies", "at_most": 0}, {"column": "equals_heldout_loose", "equals": False}],
        }
        # At most two rows with the same source as it is: line 3 is the third.
        raw["steps"][0]["filters"]["two_per_source"] = {"input": "all", "keep": [{"column": "source_exact_earlier_copies", "at_most": 1}]}

    more = reload_with(pipeline, add_loose)
    kept = rows.split_row_keys(rows.read_row_list(filtering.run_filter(more, "deduplicate", "loose_pair").row_list_path))[1].tolist()
    assert kept == [1, 5]
    kept = rows.split_row_keys(rows.read_row_list(filtering.run_filter(more, "deduplicate", "two_per_source").row_list_path))[1].tolist()
    assert kept == [1, 2, 4, 5, 6, 7, 8]


def test_the_report_page_and_the_shared_pairs():
    pipeline = computed_pipeline()
    page = StepPage(pipeline, "deduplicate")
    (preset,) = page.describe()["presets"]
    assert preset == {
        "name": "deduplicate/exact_pair", "left_out": [],
        "conditions": [{"column": "deduplicate.pair_exact_earlier_copies", "at_most": 0}, {"column": "deduplicate.equals_heldout_exact", "equals": False}],
    }
    assert rows.split_row_keys(page.kept_keys(conditions=preset["conditions"]))[1].tolist() == [1, 3, 4, 5, 6, 7]
    # The step's own section: one exact pair occurs more than once in the one dataset (lines 1 and 2).
    out_dir = report.write_report(pipeline)
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        added = json.load(handle)["additions"]["deduplicate"]
    assert added == {"Exact pairs that datasets share": {"pairs": [{"dataset": "made_up", "other_dataset": "made_up", "different_exact_pairs": 1}]}}


def test_pairs_that_two_datasets_share():
    from dataset_preprocessing.core.report import CorpusIndex

    # Six made-up rows in three datasets. The text 5 occurs in a and b; 7 occurs twice in a and once in c; 9 only once.
    hashes = np.array([5, 7, 7, 5, 9, 7], dtype=np.uint64)
    corpus = CorpusIndex.of_names(np.array(["a", "a", "a", "b", "b", "c"], dtype=object))
    shared = step_module._shared_between_datasets(step_module.group_rows(hashes), corpus)
    assert shared == [
        {"dataset": "a", "other_dataset": "a", "different_exact_pairs": 1},  # 7, twice in a
        {"dataset": "a", "other_dataset": "b", "different_exact_pairs": 1},  # 5
        {"dataset": "a", "other_dataset": "c", "different_exact_pairs": 1},  # 7
    ]
    assert step_module._shared_between_datasets(step_module.group_rows(np.array([1, 2, 3], dtype=np.uint64)), corpus.select(np.array([True, True, True, False, False, False]))) == []


if __name__ == "__main__":
    run_tests(globals())
