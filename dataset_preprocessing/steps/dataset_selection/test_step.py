"""Tests for steps/dataset_selection.

Seven made-up rows in three datasets, in two shards of four and three rows:

    row        1      2      3      4      5      6      7
    dataset    first  first  first  second second third  third
    file_id    1      1      1      2      2      3      3
    line       1      2      3      1      2      1      2

Every expected value is worked out by hand from this table. Run standalone inside the CPU
environment (it also runs under pytest):
    python dataset_preprocessing/steps/dataset_selection/test_step.py
"""

import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from dataset_preprocessing.core import filtering, rows, store  # noqa: E402
from dataset_preprocessing.core.step import StepError  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    compute_step,
    expect_error,
    made_up_pipeline_from_corpora,
    real_step_entry,
    reload_with,
    run_tests,
    step_entry,
)

STEP = "dataset_selection"
CORPORA = {
    "first": [("一つ目の文", "第一句"), ("二つ目の文", "第二句"), ("三つ目の文", "第三句")],
    "second": [("四つ目の文", "第四句"), ("五つ目の文", "第五句")],
    "third": [("六つ目の文", "第六句"), ("七つ目の文", "第七句")],
}
EVERY_ROW = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 1), (3, 2)]


def computed_pipeline():
    """The seven rows with the step of the real pipeline yaml, computed. Its filter ``selected`` leaves nothing out yet."""
    entry = real_step_entry(STEP)
    entry["filters"]["selected"]["exclude_file_ids"] = []  # the yaml's file ids are those of the real corpora
    pipeline = made_up_pipeline_from_corpora(CORPORA, [entry], shard_size=4)
    compute_step(pipeline, STEP)
    return pipeline


def kept_rows(pipeline, **filter_settings):
    """Run ``selected`` with other settings; the rows it keeps as ``(file_id, line)``, and its ``filter.yaml``."""
    changed = reload_with(pipeline, lambda raw: step_entry(raw, STEP)["filters"]["selected"].update(filter_settings))
    summary = filtering.run_filter(changed, STEP, "selected")
    file_id, line = rows.split_row_keys(rows.read_row_list(summary.row_list_path))
    with open(store.WorkFolder(changed.work_folder).filter_yaml(STEP, "selected"), encoding="utf-8") as handle:
        return list(zip(file_id.tolist(), line.tolist())), yaml.safe_load(handle)


def test_the_column_holds_the_dataset_of_every_row():
    pipeline = computed_pipeline()
    table = store.load_table(pipeline, [f"{STEP}.dataset"])
    assert list(zip(table.file_id.tolist(), table.line.tolist())) == EVERY_ROW
    assert table.columns[f"{STEP}.dataset"].tolist() == ["first"] * 3 + ["second"] * 2 + ["third"] * 2
    assert table.present[f"{STEP}.dataset"].all()


def test_a_filter_leaves_out_the_datasets_of_the_file_ids_it_names():
    pipeline = computed_pipeline()
    # No file id: every row stays, and the filter has no condition.
    kept, record = kept_rows(pipeline, exclude_file_ids=[])
    assert kept == EVERY_ROW and record["resolved"] == [] and record["counts"] == {"input": 7, "without_value": 0, "kept": 7, "dropped": 0}
    # File 2 (second) left out: the three rows of first and the two of third stay.
    kept, record = kept_rows(pipeline, exclude_file_ids=[2])
    assert kept == [(1, 1), (1, 2), (1, 3), (3, 1), (3, 2)]
    # It is recorded as a condition on the column, with the setting it came from.
    assert record["parameters"]["exclude_file_ids"] == [2] and record["counts"]["kept"] == 5
    assert [(one["column"], one["operator"], one["value"]) for one in record["resolved"]] == [(f"{STEP}.dataset", "in", ["first", "third"])]
    # Two files left out: only the rows of second stay.
    assert kept_rows(pipeline, exclude_file_ids=[3, 1])[0] == [(2, 1), (2, 2)]
    # With a condition of its own as well, a row must pass both: third is left out by the file id, second by the condition.
    kept, _ = kept_rows(pipeline, exclude_file_ids=[3], keep=[{"column": "dataset", "in": ["first", "third"]}])
    assert kept == [(1, 1), (1, 2), (1, 3)]


def test_a_wrong_file_id_stops_the_filter():
    pipeline = computed_pipeline()
    for wrong in ([9], [2, 9], ["2"], [True]):
        message = expect_error(StepError, lambda: kept_rows(pipeline, exclude_file_ids=wrong), "exclude_file_ids", "1, 2, 3")
        assert repr(wrong[-1]) in message, message
    expect_error(StepError, lambda: kept_rows(pipeline, exclude_file_ids=[1, 2, 3]), "leaves out every dataset")


if __name__ == "__main__":
    run_tests(globals())
