"""Tests for core/filtering.py and the default filter (features/17_dataset_preprocessing, todo D2).

Ten made-up rows with known values (``testing_support.MADE_UP_VALUES``): scores 1 to 10 in ingest
order, and source lengths 5, 3, 8, 8, 2, 9, 4, 8, 1, 7. Run standalone inside the CPU environment
(it also runs under pytest):
    python dataset_preprocessing/core/test_filter.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, rows, store  # noqa: E402
from dataset_preprocessing.core.config import ConfigError  # noqa: E402
from dataset_preprocessing.core.filtering import FilterError  # noqa: E402
from dataset_preprocessing.core.step import StepError, load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import MADE_UP_ROWS, expect_error, made_up_scored_pipeline, run_tests  # noqa: E402

ALPHA = [(1, line) for line in range(1, 7)]
BETA = [(2, line) for line in range(1, 5)]


def kept_scores(conditions, missing="stop", input="all", **setup):
    """Run one filter of made-up conditions on the ten rows; return the scores of the rows it keeps."""
    filters = {"under_test": {"input": input, "keep": conditions, "missing": missing}}
    pipeline = made_up_scored_pipeline(filters, **setup)
    if input != "all":
        filtering.run_filter(pipeline, "lengths", "short", write_report=False)  # the row list the input names
    summary = filtering.run_filter(pipeline, "quality", "under_test", write_report=False)
    kept = rows.read_row_list(summary.row_list_path)
    assert summary.rows_kept == kept.size
    table = store.load_table(pipeline, ["lengths.score"], rows=kept)  # 'lengths' holds the known score of every row
    return [int(score) for score in table.columns["lengths.score"]]


def test_fixed_conditions():
    assert kept_scores([{"column": "score", "at_least": 4}]) == [4, 5, 6, 7, 8, 9, 10]
    assert kept_scores([{"column": "score", "at_most": 7}]) == [1, 2, 3, 4, 5, 6, 7]
    assert kept_scores([{"column": "score", "at_least": 4.5}]) == [5, 6, 7, 8, 9, 10]
    assert kept_scores([{"column": "longer_side", "equals": "source"}]) == [1, 3, 6, 8, 10]
    assert kept_scores([{"column": "longer_side", "in": ["equal", "target"]}]) == [2, 4, 5, 7, 9]
    assert kept_scores([{"column": "source_is_empty", "equals": False}]) == [1, 2, 3, 4, 6, 7, 8, 10]
    assert kept_scores([{"column": "source_is_empty", "equals": True}]) == [5, 9]
    assert kept_scores([{"column": "source_characters", "equals": 8}]) == [3, 4, 8]
    assert kept_scores([{"column": "source_characters", "in": [1, 2, 3]}]) == [2, 5, 9]
    assert kept_scores([]) == list(range(1, 11))  # no condition: every input row


def test_all_conditions_must_hold():
    assert kept_scores([{"column": "score", "at_least": 4}, {"column": "score", "at_most": 7}]) == [4, 5, 6, 7]
    both = [{"column": "longer_side", "equals": "source"}, {"column": "source_characters", "at_least": 8}]
    assert kept_scores(both) == [3, 6, 8]


def test_relative_conditions_against_hand_computed_thresholds():
    # scores 1..10. Dropping the bottom 0.3 drops the 3 lowest: the lowest kept score is 4.
    assert kept_scores([{"column": "score", "drop_bottom_fraction": 0.3}]) == [4, 5, 6, 7, 8, 9, 10]
    # the top 0.25 of 10 rows is 2 rows (rounded down): the highest kept score is 8
    assert kept_scores([{"column": "score", "drop_top_fraction": 0.25}]) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert kept_scores([{"column": "score", "keep_top_rows": 3}]) == [8, 9, 10]
    assert kept_scores([{"column": "score", "keep_bottom_rows": 2}]) == [1, 2]
    assert kept_scores([{"column": "score", "keep_top_rows": 100}]) == list(range(1, 11))  # more than there are
    assert kept_scores([{"column": "score", "drop_bottom_fraction": 0.0}]) == list(range(1, 11))
    assert kept_scores([{"column": "score", "drop_top_fraction": 0.99}]) == [1]

    # ties are kept. Source lengths sorted: 1 2 3 4 5 7 8 8 8 9.
    # Dropping the top 0.2 (2 rows) would cut inside the three 8s: the threshold is 8 and only the 9 goes.
    assert kept_scores([{"column": "source_characters", "drop_top_fraction": 0.2}]) == [1, 2, 3, 4, 5, 7, 8, 9, 10]
    # The 3 longest are 9, 8, 8, and a third row also has 8: four rows are kept.
    assert kept_scores([{"column": "source_characters", "keep_top_rows": 3}]) == [3, 4, 6, 8]
    assert kept_scores([{"column": "source_characters", "keep_bottom_rows": 2}]) == [5, 9]
    assert kept_scores([{"column": "source_characters", "drop_bottom_fraction": 0.5}]) == [3, 4, 6, 8, 10]

    # each relative condition is resolved on the input rows, not on what the other conditions left
    halves = [{"column": "score", "drop_bottom_fraction": 0.5}, {"column": "score", "drop_top_fraction": 0.5}]
    assert kept_scores(halves) == []  # at least 6 and at most 5
    assert filtering.rows_in_fraction(0.29, 100) == 29 and filtering.rows_in_fraction(0.1, 30) == 3


def test_relative_conditions_depend_on_the_input_rows():
    # the same condition on another input row list resolves to another threshold (plan R14)
    half = [{"column": "score", "drop_bottom_fraction": 0.5}]
    assert kept_scores(half) == [6, 7, 8, 9, 10]
    # 'lengths/short' holds the rows with scores 1, 2, 5, 7, 9: half of 5 rows is 2, so the threshold is 5, not 6
    assert kept_scores(half, input="lengths/short") == [5, 7, 9]


def test_a_column_of_another_step():
    filters = {"under_test": {"input": "all", "keep": [{"column": "lengths.source_characters", "at_most": 4}, {"column": "score", "at_least": 3}]}}
    pipeline = made_up_scored_pipeline(filters)
    step = load_step(pipeline.step("quality"), pipeline)
    assert step.filter_columns(pipeline.filter("quality", "under_test")) == ["lengths.source_characters", "quality.score"]
    summary = filtering.run_filter(pipeline, "quality", "under_test", write_report=False)
    kept = rows.read_row_list(summary.row_list_path)
    assert kept.tolist() == rows.row_keys([1, 2, 2], [5, 1, 3]).tolist()  # lengths 2, 4, 1 with scores 5, 7, 9


def test_a_missing_value_stops_the_filter_or_drops_the_row():
    scored = [row for row in MADE_UP_ROWS if row not in ((1, 2), (2, 4))]  # 'quality' was not run on two rows
    condition = [{"column": "score", "at_least": 0}]
    message = expect_error(
        FilterError, lambda: kept_scores(condition, rows_with_quality=scored), "2 of 10 input rows have no value", "quality.score", "missing: drop"
    )
    assert "quality/under_test" in message
    assert kept_scores(condition, missing="drop", rows_with_quality=scored) == [1, 3, 4, 5, 6, 7, 8, 9]
    # a relative condition is then resolved over the rows that have a value: half of 8 rows
    assert kept_scores([{"column": "score", "drop_bottom_fraction": 0.5}], missing="drop", rows_with_quality=scored) == [6, 7, 8, 9]
    # also for a whole-number column, where a row without a value holds a filler 0 that must not be ranked:
    # the 8 lengths are 5 8 8 2 9 4 8 1, sorted 1 2 4 5 8 8 8 9; dropping half leaves the threshold 8
    assert kept_scores([{"column": "source_characters", "drop_bottom_fraction": 0.5}], missing="drop", rows_with_quality=scored) == [3, 4, 6, 8]
    # a column of another step that has every row is not affected
    assert kept_scores([{"column": "lengths.score", "at_least": 9}], rows_with_quality=scored) == [9, 10]
    # the counts are recorded
    filters = {"under_test": {"input": "all", "keep": condition, "missing": "drop"}}
    pipeline = made_up_scored_pipeline(filters, rows_with_quality=scored)
    summary = filtering.run_filter(pipeline, "quality", "under_test", write_report=False)
    assert (summary.rows_in, summary.rows_without_value, summary.rows_kept) == (10, 2, 8)


def test_not_a_number_fails_every_numeric_condition():
    scores = [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert kept_scores([{"column": "score", "at_least": 0}], values={"score": scores}) == [1, 2, 4, 5, 6, 7, 8, 9, 10]
    assert kept_scores([{"column": "score", "at_most": 100}], values={"score": scores}) == [1, 2, 4, 5, 6, 7, 8, 9, 10]
    # it is left out of the ranking too: the bottom third of the 9 numbers is 1, 2 and 4
    kept = kept_scores([{"column": "score", "drop_bottom_fraction": 0.34}], values={"score": scores})
    assert kept == [5, 6, 7, 8, 9, 10]
    # the top 0.12 of the 9 numbers is 1 row (of 10 values it would be 1 as well, but counted from the NaN)
    assert kept_scores([{"column": "score", "drop_top_fraction": 0.12}], values={"score": scores}) == [1, 2, 4, 5, 6, 7, 8, 9]


def test_conditions_that_do_not_fit_their_column_are_refused():
    expect_error(FilterError, lambda: kept_scores([{"column": "longer_side", "at_least": 3}]), "not numeric")
    expect_error(FilterError, lambda: kept_scores([{"column": "longer_side", "drop_top_fraction": 0.1}]), "not numeric")
    expect_error(store.StoreError, lambda: kept_scores([{"column": "absent_column", "at_least": 3}]))
    # a column of a step that is not in the pipeline is refused when the config is read
    expect_error(ConfigError, lambda: kept_scores([{"column": "absent_step.score", "at_least": 3}]), "absent_step", "not in the pipeline")


def test_run_filter_writes_the_row_list_and_the_record():
    filters = {
        "upper": {
            "input": ["all", "lengths/short"],
            "keep": [{"column": "score", "drop_bottom_fraction": 0.4}, {"column": "longer_side", "in": ["source", "target"]}],
        },
        "after_upper": {"input": "quality/upper", "keep": [{"column": "score", "at_most": 8}]},
    }
    pipeline = made_up_scored_pipeline(filters)
    work_folder = store.WorkFolder(pipeline.work_folder)
    expect_error(rows.RowListError, lambda: filtering.run_filter(pipeline, "quality", "upper"), "lengths/short", "has not been run")
    assert filtering.read_filter_record(work_folder, "quality", "upper") is None

    short = filtering.run_filter(pipeline, "lengths", "short", write_report=False)
    assert short.rows_kept == 5  # source lengths at most 5: 5, 3, 2, 4, 1 -> scores 1, 2, 5, 7, 9
    summary = filtering.run_filter(pipeline, "quality", "upper")
    # the input is the rows in both lists: scores 1, 2, 5, 7, 9. Dropping the bottom 0.4 of 5 rows drops 2:
    # the threshold is 5. Of 5, 7, 9 the row with score 7 has 'equal' sides and goes.
    assert (summary.rows_in, summary.rows_kept) == (5, 2)
    kept = rows.read_row_list(work_folder.filter_row_list("quality", "upper"))
    assert kept.tolist() == rows.row_keys([1, 2], [5, 3]).tolist()

    record = filtering.read_filter_record(work_folder, "quality", "upper")
    assert record["step"] == "quality" and record["filter"] == "upper"
    assert [(entry["name"], entry["rows"]) for entry in record["input"]] == [("all", 10), ("lengths/short", 5)]
    assert record["input"][1]["digest"] == filtering.row_list_digest(rows.read_row_list(short.row_list_path))
    assert record["parameters"]["keep"] == [{"column": "score", "drop_bottom_fraction": 0.4}, {"column": "longer_side", "in": ["source", "target"]}]
    assert record["parameters"]["missing"] == "stop"
    assert record["resolved"][0] == {
        "column": "quality.score", "operator": "drop_bottom_fraction", "value": 0.4, "rows_passing": 3,
        "resolved": {"operator": "at_least", "value": 5.0},  # the threshold the fraction resolved to
    }
    assert record["resolved"][1] == {"column": "quality.longer_side", "operator": "in", "value": ["source", "target"], "rows_passing": 4}
    assert record["counts"] == {"input": 5, "without_value": 0, "kept": 2, "dropped": 3}
    assert record["kept_digest"] == filtering.row_list_digest(kept)
    assert os.path.isfile(os.path.join(work_folder.filter_report_dir("quality", "upper"), "report.html"))

    # running it again gives the same row list
    again = filtering.run_filter(pipeline, "quality", "upper")
    assert again.rows_kept == 2
    assert rows.read_row_list(work_folder.filter_row_list("quality", "upper")).tolist() == kept.tolist()
    assert filtering.read_filter_record(work_folder, "quality", "upper")["kept_digest"] == record["kept_digest"]

    # a filter's output is a row list like any other: the next filter takes it as input
    after = filtering.run_filter(pipeline, "quality", "after_upper", write_report=False)
    assert (after.rows_in, after.rows_kept) == (2, 1)  # scores 5 and 9; at most 8 keeps the 5
    expect_error(Exception, lambda: filtering.run_filter(pipeline, "quality", "absent"), "no filter 'absent'")


def test_step_loading_and_checked_columns():
    pipeline = made_up_scored_pipeline()
    step = load_step(pipeline.step("quality"), pipeline)
    assert type(step).__name__ == "FakeScoreStep" and step.name == "quality"
    assert step.column_name("score") == "quality.score" and step.column_name("lengths.score") == "lengths.score"
    assert step.report_columns() == ["quality.score", "quality.source_characters", "quality.longer_side", "quality.source_is_empty"]
    assert [step.columns[name].kind for name in step.columns] == ["number", "number", "label", "flag"]

    from dataset_preprocessing.core.step import ShardRows

    shard_rows = ShardRows(shard=0, keys=rows.row_keys([1, 1], [1, 2]), source=["作り物", ""], target=["编造的", "编"])
    computed = step.checked_columns(shard_rows, step.compute(shard_rows))
    assert computed["score"].dtype == np.float32 and computed["source_characters"].tolist() == [3, 0]
    assert computed["longer_side"].tolist() == ["equal", "target"] and computed["source_is_empty"].tolist() == [False, True]
    assert 0 <= computed["score"][0] < 1
    again = step.checked_columns(shard_rows, step.compute(shard_rows))
    assert again["score"].tolist() == computed["score"].tolist()  # the same text, the same score
    assert step.compute_calls() == [(0, 2), (0, 2)]  # the fake step counts its calls

    expect_error(StepError, lambda: step.checked_columns(shard_rows, {"score": [0.5, 0.5]}), "declares")
    wrong_length = dict(step.compute(shard_rows), score=[0.5])
    expect_error(StepError, lambda: step.checked_columns(shard_rows, wrong_length), "1 values for 2 rows")

    import dataclasses

    absent_type = dataclasses.replace(pipeline.step("quality"), type="absent_type")
    expect_error(StepError, lambda: load_step(absent_type, pipeline), "absent_type")


if __name__ == "__main__":
    run_tests(globals())
