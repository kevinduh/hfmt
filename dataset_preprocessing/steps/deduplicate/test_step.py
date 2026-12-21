"""Tests for steps/deduplicate.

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
from dataset_preprocessing.core import filtering, store  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    expect_error,
    load_step_module,
    made_up_pipeline_from_corpora,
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
    assert step_module.normalised_text("  Ａ １ ") == "a 1" and step_module.text_levels("  Ａ １ ")[2] == "a0"  # no space at the ends, one inside
    # NFKC expands ㈱ to (株) and ① to 1; the loose level then drops the brackets and writes the digit as 0.
    assert step_module.text_levels("㈱テスト①") == ("㈱テスト①", "(株)テスト1", "株テスト0")
    # A number in kanji is not a digit and stays.
    assert step_module.text_levels("三人、3人。")[2] == "三人0人"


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


# Seven made-up rows in three datasets, for the step with a selection of datasets as its input:
#
#   row        1      2      3       4       5      6      7
#   dataset    first  first  second  second  third  third  third
#   pair       hello  test   hello   other   hello  test   other
#
# Earlier rows with the same pair, among all seven rows:        0 0 1 0 2 1 1
# With second left out, among the rows 1 2 5 6 7:               0 0 . . 1 1 0
# Row 7 is the one that shows it: its only earlier copy is row 4, a row of the dataset that is left out.
HELLO, TEST, OTHER = ("こんにちは", "你好"), ("テスト", "测试"), ("別の文", "别的句子")
THREE_DATASETS = {"first": [HELLO, TEST], "second": [HELLO, OTHER], "third": [HELLO, TEST, OTHER]}


def selected_pipeline(exclude_file_ids):
    """The seven rows with ``dataset_selection`` and ``deduplicate`` as the real yaml has them: the second reads the first one's filter."""
    selection = real_step_entry("dataset_selection")
    selection["filters"]["selected"]["exclude_file_ids"] = exclude_file_ids
    entry = step_entry()
    entry["input"] = "dataset_selection/selected"
    pipeline = made_up_pipeline_from_corpora(THREE_DATASETS, [selection, entry], shard_size=3, heldout_dir=made_up_heldout_dir())
    compute_step(pipeline, "dataset_selection")
    filtering.run_filter(pipeline, "dataset_selection", "selected")
    return pipeline


def test_copies_are_counted_among_the_selected_datasets():
    pipeline = selected_pipeline(exclude_file_ids=[2])
    compute_step(pipeline, "deduplicate")
    names = [f"deduplicate.{name}" for name in step_module.DeduplicateStep.columns]
    table = store.load_table(pipeline, names)
    copies = "deduplicate.pair_exact_earlier_copies"
    # The rows of the dataset that is left out have no value; the others are counted among themselves.
    assert table.present[copies].tolist() == [True, True, False, False, True, True, True]
    assert table.columns[copies][table.present[copies]].tolist() == [0, 0, 1, 1, 0]
    # Every column equals that of the same five rows ingested without the dataset.
    without = made_up_pipeline_from_corpora(
        {"first": THREE_DATASETS["first"], "third": THREE_DATASETS["third"]}, [step_entry()], shard_size=3, heldout_dir=made_up_heldout_dir()
    )
    compute_step(without, "deduplicate")
    alone = store.load_table(without, names)
    for name in names:
        assert table.present[name].tolist() == table.present[copies].tolist(), name
        assert table.columns[name][table.present[name]].tolist() == alone.columns[name].tolist(), name
    # The step's folder says which rows the counts were made among.
    step_dir = store.WorkFolder(pipeline.work_folder).step_dir("deduplicate")
    with open(os.path.join(step_dir, step_module.COUNTED_ROWS_FILE), encoding="utf-8") as handle:
        counted = json.load(handle)
    assert counted["input"] == ["dataset_selection/selected"] and counted["rows"] == 5

    # Another selection, its filter run again: the stored counts no longer hold, and the step says what to remove.
    changed = reload_with(pipeline, lambda raw: raw["steps"][0]["filters"]["selected"].update(exclude_file_ids=[3]))
    filtering.run_filter(changed, "dataset_selection", "selected")
    check = load_step(changed.step("deduplicate"), changed).check_compute  # what a launch runs before it submits anything
    message = expect_error(StepError, check, "stored counts were made among other rows", step_dir)
    assert "4 rows" in message  # first and second: the rows of the input now
    # The selection it was computed with still passes: nothing is left to compute.
    filtering.run_filter(pipeline, "dataset_selection", "selected")
    compute_step(pipeline, "deduplicate")


def test_values_stored_without_a_note_of_their_rows_were_counted_among_all_rows():
    # Values and no counted_rows.json: stored when copies were counted among every ingested row.
    on_all_rows = made_up_pipeline_from_corpora(THREE_DATASETS, [step_entry()], shard_size=3, heldout_dir=made_up_heldout_dir())
    compute_step(on_all_rows, "deduplicate")
    os.remove(os.path.join(store.WorkFolder(on_all_rows.work_folder).step_dir("deduplicate"), step_module.COUNTED_ROWS_FILE))
    assert load_step(on_all_rows.step("deduplicate"), on_all_rows).input_rows().size == 7  # the input is every row: they hold
    # The same with an input that leaves a dataset out: they do not hold.
    pipeline = selected_pipeline(exclude_file_ids=[2])
    compute_step(pipeline, "deduplicate")
    os.remove(os.path.join(store.WorkFolder(pipeline.work_folder).step_dir("deduplicate"), step_module.COUNTED_ROWS_FILE))
    expect_error(StepError, lambda: load_step(pipeline.step("deduplicate"), pipeline).input_rows(), "stored counts were made among other rows")
    # Nothing stored yet: any input passes, and only a job notes it.
    fresh = selected_pipeline(exclude_file_ids=[2])
    step = load_step(fresh.step("deduplicate"), fresh)
    assert step.input_rows().size == 5 and not os.path.exists(os.path.join(store.WorkFolder(fresh.work_folder).step_dir("deduplicate"), step_module.COUNTED_ROWS_FILE))


if __name__ == "__main__":
    run_tests(globals())
