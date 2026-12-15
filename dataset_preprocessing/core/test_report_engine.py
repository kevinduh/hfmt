"""Tests for core/report_engine.py: what the pages of the report server are answered with (features/17_dataset_preprocessing, todo U).

Ten made-up rows with known values (``testing_support.MADE_UP_VALUES``), in ingest order:

    row                 1  2  3  4  5  6  7  8  9  10
    score               1  2  3  4  5  6  7  8  9  10
    source_characters   5  3  8  8  2  9  4  8  1  7
    source_is_empty     -  -  -  -  T  -  -  -  T  -
    longer_side         source target source equal target source equal source target source

Rows 1 to 6 are lines 1 to 6 of the corpus ``alpha`` (file 1), rows 7 to 10 lines 1 to 4 of ``beta``
(file 2), in three shards. Both steps, ``lengths`` and ``quality``, hold these columns. ``lengths``
has one filter in the pipeline yaml, ``short``: a source of at most 5 characters (rows 1, 2, 5, 7, 9).

The engine counts on all rows, so every expected number here is worked out by hand from the table,
and the rows it keeps are compared with those the pipeline's own filter keeps.
Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_report_engine.py
"""

import os
import shutil
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, report_engine, rows  # noqa: E402
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR  # noqa: E402
from dataset_preprocessing.core.report_engine import EngineError, StepPage  # noqa: E402
from dataset_preprocessing.core.step import LABEL  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MADE_UP_ROWS,
    expect_error,
    made_up_scored_pipeline,
    made_up_source,
    made_up_target,
    reload_with,
    run_tests,
    step_entry,
)

SHORT = {"name": "lengths/short", "conditions": [{"column": "lengths.source_characters", "at_most": 5}], "left_out": []}
AT_LEAST_4 = {"column": "quality.score", "at_least": 4.0}  # keeps rows 4 to 10
AT_MOST_5 = {"column": "lengths.source_characters", "at_most": 5}  # keeps rows 1 2 5 7 9
LENGTHS = "lengths.source_characters"


def lines_of(row_ids):
    """Made-up rows as their numbers 1 to 10."""
    return [MADE_UP_ROWS.index(tuple(row)) + 1 for row in row_ids]


def of_bars(column_answer, key):
    """One count of every bar of a column's chart: ``all``, ``kept_by_others`` or ``kept``."""
    return [bar[key] for bar in column_answer["bars"]]


def kept_lines(page, **state):
    file_id, line = rows.split_row_keys(page.kept_keys(**state))
    return lines_of(zip(file_id.tolist(), line.tolist()))


def listed_lines(answer):
    return lines_of((row["file_id"], row["line"]) for row in answer["rows"])


def both_steps(pipeline=None):
    """A page with the columns of both steps: that of ``quality``, with those of ``lengths`` added."""
    return StepPage(pipeline or made_up_scored_pipeline(), "quality", ["lengths"])


def kept_by_the_pipeline(pipeline, page_yaml):
    """Paste the page's ``keep:`` lines into a filter of the pipeline, run the real filter, return its rows as numbers."""
    settings = yaml.safe_load(page_yaml)

    def add(raw):
        step_entry(raw, "quality").setdefault("filters", {})["from_the_page"] = {"input": "all", **settings}

    summary = filtering.run_filter(reload_with(pipeline, add), "quality", "from_the_page")
    file_id, line = rows.split_row_keys(rows.read_row_list(summary.row_list_path))
    return lines_of(zip(file_id.tolist(), line.tolist())), summary


# ----------------------------------------------------------------------------------------------
# What a page holds
# ----------------------------------------------------------------------------------------------


def test_slider_stops():
    # Few distinct values: each is a stop. A threshold of a configured filter is added even when no row has that value.
    few = np.array([1, 1, 2, 2, 2, 5], dtype=np.int32)
    assert report_engine.candidate_thresholds(few).tolist() == [1, 2, 5]
    assert report_engine.candidate_thresholds(few, also=[3, 9, 2]).tolist() == [1, 2, 3, 5, 9]
    # Many distinct values, 1 to 100,000: stops at even ranks, with extra ones close to each end.
    grid = report_engine.candidate_thresholds(np.arange(1, 100_001, dtype=np.int32))
    assert grid[0] == 1 and grid[-1] == 100_000 and np.all(np.diff(grid) > 0)
    assert 150 < grid.size <= report_engine.GRID_POINTS + 1 + 2 * len(report_engine.TAIL_SHARES)
    assert {2, 51, 501, 99_500, 99_950, 99_999} <= set(grid.tolist())  # 0.001 %, 0.05 %, 0.5 % of the rows from each end
    # Up to 2,000 distinct values, all are offered (a length in characters); one more and the ranks are used.
    assert report_engine.candidate_thresholds(np.repeat(np.arange(2000), 3)).size == 2000
    assert report_engine.candidate_thresholds(np.repeat(np.arange(2001), 3)).size < 300
    assert report_engine.candidate_thresholds(np.zeros(0, dtype=np.float32)).size == 0


def test_the_page_of_a_step_against_the_made_up_rows():
    pipeline = made_up_scored_pipeline()
    page = StepPage(pipeline, "lengths")
    described = page.describe()
    assert (described["pipeline"], described["step"], described["steps"], described["extra_steps"]) == ("made_up", "lengths", ["lengths", "quality"], [])
    assert (described["rows"], described["rows_in"], described["row_lists"]) == ("all", 10, ["all"])  # the filter has not been run: no row list of it
    assert described["corpora"] == [{"name": "alpha", "rows": 6}, {"name": "beta", "rows": 4}]
    assert described["presets"] == [SHORT] and described["sections"] == [] and described["text"] is True and described["left_out_columns"] == []
    # A step's page holds its own columns.
    score, lengths, side, empty = described["columns"]
    assert [column["name"] for column in described["columns"]] == [f"lengths.{name}" for name in ("score", "source_characters", "longer_side", "source_is_empty")]
    assert (score["kind"], score["step"], score["short"], score["description"]) == ("number", "lengths", "score", "a made-up score between 0 and 1")
    assert score["grid"] == [float(value) for value in range(1, 11)] and "bars" not in score  # the bars come with the counts
    # the lengths 5 3 8 8 2 9 4 8 1 7: every distinct value is a stop
    assert lengths["grid"] == [1, 2, 3, 4, 5, 7, 8, 9]
    # 'source' five times, 'target' three times, 'equal' twice: most frequent first
    assert (side["kind"], side["labels"], side["named_labels"]) == ("label", ["source", "target", "equal"], 3) and empty["kind"] == "flag"

    # With no condition every row is kept; a bar holds all its rows.
    answer = page.evaluate()
    assert (answer["rows"], answer["kept"], answer["cut"], answer["without_value"], answer["yaml"]) == (10, 10, 0, 0, "keep: []")
    assert answer["datasets"] == [{"name": "alpha", "rows": 6, "selected": True, "kept": 6}, {"name": "beta", "rows": 4, "selected": True, "kept": 4}]
    # Whole numbers get a bar each, 1 to 9; every fine bin is one length, so the bar of length n is the slot n.
    lengths = answer["columns"][LENGTHS]
    assert lengths["with_value"] == 10 and [bar["kind"] for bar in lengths["bars"]] == ["range"] * 9
    assert [(bar["from"], bar["to"], bar["slots"]) for bar in lengths["bars"]] == [(n + 0.5, n + 1.5, [n + 1, n + 1]) for n in range(9)]
    assert of_bars(lengths, "all") == of_bars(lengths, "kept_by_others") == of_bars(lengths, "kept") == [1, 1, 1, 1, 1, 0, 1, 3, 1]
    # The scores 1 to 10 in 4,000 fine bins from 1 to 10: 59 bars of 67 fine bins each cover 1 to 9.83; the bar at
    # the end above holds the score 10. Every row is in a bar.
    score = answer["columns"]["lengths.score"]
    assert [bar["kind"] for bar in score["bars"]] == ["range"] * 59 + ["above"] and score["bars"][-1]["all"] == 1 and sum(of_bars(score, "all")) == 10
    assert all(bar["slots"][1] - bar["slots"][0] == 66 for bar in score["bars"][:-1]) and score["bars"][0]["from"] == 1.0
    assert abs(score["bars"][-1]["from"] - (1 + 59 * 67 * 9 / 4000)) < 1e-9 and score["bars"][-1]["to"] == 10.0
    assert [(bar["label"], bar["slots"]) for bar in answer["columns"]["lengths.source_is_empty"]["bars"]] == [("false", [0, 0]), ("true", [1, 1])]
    assert of_bars(answer["columns"]["lengths.source_is_empty"], "all") == [8, 2] and of_bars(answer["columns"]["lengths.longer_side"], "all") == [5, 3, 2]
    assert [bar["label"] for bar in answer["columns"]["lengths.longer_side"]["bars"]] == ["source", "target", "equal"]

    # Once the filter has been run its row list can be looked at: the five rows it kept.
    filtering.run_filter(pipeline, "lengths", "short")
    assert page.row_lists() == ["all", "lengths/short"]
    short = page.describe("lengths/short")
    assert (short["rows"], short["rows_in"]) == ("lengths/short", 5) and short["corpora"] == [{"name": "alpha", "rows": 3}, {"name": "beta", "rows": 2}]
    assert kept_lines(page, rows="lengths/short") == [1, 2, 5, 7, 9]
    # The chart of a row list covers its rows only: the lengths 1 to 5.
    assert of_bars(page.evaluate("lengths/short")["columns"][LENGTHS], "all") == [1, 1, 1, 1, 1]


def test_a_page_adds_the_columns_its_filters_use_and_those_of_other_steps():
    filters = {"wordy": {"input": "all", "keep": [{"column": "lengths.source_characters", "at_least": 3}, {"column": "score", "at_least": 2}]}}
    pipeline = made_up_scored_pipeline(filters)
    names = [column["name"] for column in StepPage(pipeline, "quality").describe()["columns"]]
    assert names == [f"quality.{name}" for name in ("score", "source_characters", "longer_side", "source_is_empty")] + [LENGTHS]
    with_lengths = StepPage(pipeline, "quality", ["lengths", "quality", "lengths"])  # asked for twice, or the step itself: once
    assert with_lengths.extra_steps == ["lengths"] and with_lengths.describe()["extra_steps"] == ["lengths"]
    assert [column["step"] for column in with_lengths.describe()["columns"]] == ["quality"] * 4 + ["lengths"] * 4
    # Only the step's own filters are its page's starting conditions.
    assert [preset["name"] for preset in with_lengths.describe()["presets"]] == ["quality/wordy"]
    assert [preset["name"] for preset in StepPage(pipeline, "lengths").describe()["presets"]] == ["lengths/short"]


def test_configured_filters_become_conditions():
    filters = {
        # the lowest 30 % of ten scores are three rows: the threshold is the fourth score, 4
        "upper": {"input": "all", "keep": [{"column": "score", "drop_bottom_fraction": 0.3}]},
        "wordy": {"input": "all", "keep": [
            {"column": "lengths.source_characters", "at_least": 2.5},  # a whole number of characters: at least 3
            {"column": "lengths.source_characters", "at_most": 6.5},  # at most 6, a length no row has
            {"column": "source_is_empty", "equals": False},
            {"column": "longer_side", "in": ["source", "equal"]},
        ]},
        "odd": {"input": "all", "keep": [{"column": "score", "equals": 3}, {"column": "longer_side", "equals": "target"}]},
    }
    pipeline = made_up_scored_pipeline(filters)
    page = StepPage(pipeline, "quality")
    described = page.describe()
    assert described["presets"] == [
        {"name": "quality/upper", "conditions": [{"column": "quality.score", "at_least": 4.0}], "left_out": []},
        {"name": "quality/wordy", "conditions": [
            {"column": LENGTHS, "at_least": 3}, {"column": LENGTHS, "at_most": 6},
            {"column": "quality.source_is_empty", "equals": False}, {"column": "quality.longer_side", "in": ["source", "equal"]},
        ], "left_out": []},
        {"name": "quality/odd", "conditions": [{"column": "quality.longer_side", "in": ["target"]}],
         "left_out": ["quality.score equals: the page has no control for it"]},
    ]
    # Every threshold of a filter is a stop of its slider: 3 and 6 are, though no row has 6 characters.
    assert described["columns"][4]["name"] == LENGTHS and described["columns"][4]["grid"] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    # Each filter's conditions, applied by the page, keep the rows the pipeline's own filter writes.
    for preset in described["presets"][:2]:
        step_name, filter_name = preset["name"].split("/")
        summary = filtering.run_filter(pipeline, step_name, filter_name)
        assert np.array_equal(page.kept_keys(conditions=preset["conditions"]), rows.read_row_list(summary.row_list_path)), preset["name"]
    assert kept_lines(page, conditions=described["presets"][0]["conditions"]) == [4, 5, 6, 7, 8, 9, 10]
    assert kept_lines(page, conditions=described["presets"][1]["conditions"]) == [1, 7]  # lengths 3 to 6, not empty, source or equal

    # A relative condition is resolved on the rows the page is about. On the rows of lengths/short (scores 1 2 5 7 9),
    # the lowest 30 % is one row (1.5, rounded down), so the threshold is the second score, 2.
    filtering.run_filter(pipeline, "lengths", "short")
    assert page.describe("lengths/short")["presets"][0]["conditions"] == [{"column": "quality.score", "at_least": 2.0}]

    # A filter that names a column without values: said, and the column is left out of the page.
    no_quality = made_up_scored_pipeline(rows_with_quality=[])
    uses_quality = reload_with(no_quality, lambda raw: step_entry(raw, "lengths")["filters"].update(
        scored={"input": "all", "keep": [{"column": "quality.score", "at_least": 4}, {"column": "source_characters", "at_most": 8}]}))
    described = StepPage(uses_quality, "lengths").describe()
    assert described["left_out_columns"] == ["quality.score"]
    assert described["presets"][1] == {"name": "lengths/scored", "conditions": [{"column": LENGTHS, "at_most": 8}], "left_out": ["quality.score has no values yet"]}
    expect_error(EngineError, lambda: StepPage(no_quality, "quality"), "has no values yet. Run its compute first.")

    # A step whose filter is its own code (as de-duplication's will be) cannot be shown as conditions.
    steps_dir = tempfile.mkdtemp(prefix="steps_")
    os.makedirs(os.path.join(steps_dir, "fake_score"))
    with open(os.path.join(DEFAULT_STEPS_DIR, "fake_score", "step.py"), encoding="utf-8") as handle:
        source = handle.read() + "\n\ndef _own_filter(self, table, filter_config):\n    raise NotImplementedError\n\n\nFakeScoreStep.filter = _own_filter\n"
    with open(os.path.join(steps_dir, "fake_score", "step.py"), "w", encoding="utf-8") as handle:
        handle.write(source)
    own = StepPage(made_up_scored_pipeline(), "lengths", steps_dir=steps_dir).describe()["presets"]
    assert own == [{"name": "lengths/short", "conditions": [], "left_out": ["this step decides which rows to keep in its own way"]}]


def test_the_row_list_a_page_opens_on():
    # A step whose filters all read the same row list opens on it, once that row list exists.
    filters = {"good": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 4}]}}
    pipeline = made_up_scored_pipeline(filters)
    assert StepPage(pipeline, "quality").default_rows() == "all"  # lengths/short has not been run
    filtering.run_filter(pipeline, "lengths", "short")
    page = StepPage(pipeline, "quality")
    assert page.default_rows() == "lengths/short" and page.describe()["rows"] == "lengths/short" and page.describe()["rows_in"] == 5
    assert page.evaluate()["rows"] == 5 and page.evaluate("all")["rows"] == 10
    # of the rows 1 2 5 7 9, the scores 5, 7 and 9 are at least 4
    assert kept_lines(page, conditions=[AT_LEAST_4]) == [5, 7, 9] and kept_lines(page, rows="all", conditions=[AT_LEAST_4]) == [4, 5, 6, 7, 8, 9, 10]
    assert StepPage(pipeline, "lengths").default_rows() == "all"


# ----------------------------------------------------------------------------------------------
# Conditions: against the pipeline's own filter, and by hand
# ----------------------------------------------------------------------------------------------


def test_the_page_keeps_the_rows_the_pipeline_keeps():
    pipeline = made_up_scored_pipeline()
    page = both_steps(pipeline)
    scenarios = [
        ([], list(range(1, 11))),
        ([AT_LEAST_4], list(range(4, 11))),
        # scores 3 to 8 are rows 3 to 8, with the lengths 8 8 2 9 4 8: the 9 (row 6) fails 'at most 8'
        ([{"column": "quality.score", "at_least": 3.0, "at_most": 8.0}, {"column": LENGTHS, "at_most": 8}], [3, 4, 5, 7, 8]),
        # the source is not empty (all but rows 5 and 9) and the longer side is 'source' or 'equal' (rows 1 3 4 6 7 8 10)
        ([{"column": "lengths.source_is_empty", "equals": False}, {"column": "quality.longer_side", "in": ["source", "equal"]}], [1, 3, 4, 6, 7, 8, 10]),
        ([{"column": "quality.source_is_empty", "equals": True}], [5, 9]),
    ]
    answers = []
    for conditions, expected in scenarios:
        answer = page.evaluate(conditions=conditions)
        answers.append(answer)
        assert kept_lines(page, conditions=conditions) == expected, conditions
        assert (answer["rows"], answer["kept"], answer["cut"], answer["without_value"]) == (10, len(expected), 10 - len(expected), 0)
        # The settings the page prints, pasted into the pipeline, give the same rows from the real filter.
        from_pipeline, summary = kept_by_the_pipeline(pipeline, answer["yaml"])
        assert from_pipeline == expected and summary.rows_kept == len(expected), (conditions, answer["yaml"])
    assert answers[1]["yaml"] == "keep:\n  - {column: quality.score, at_least: 4}"
    assert answers[2]["yaml"].splitlines() == [
        "keep:", "  - {column: quality.score, at_least: 3}", "  - {column: quality.score, at_most: 8}",
        "  - {column: lengths.source_characters, at_most: 8}",
    ]
    assert answers[3]["yaml"].splitlines()[1:] == ["  - {column: lengths.source_is_empty, equals: false}", '  - {column: quality.longer_side, in: ["source", "equal"]}']
    # What a condition does alone, and at each end: scores of at least 4 keep 7 rows and cut 3 at the bottom.
    score = answers[1]["columns"]["quality.score"]
    assert (score["alone"], score["cut_bottom"], score["cut_top"], score["cut_after_others"]) == (7, 3, 0, 3)
    assert [(one["name"], one["rows"], one["kept"]) for one in answers[1]["datasets"]] == [("alpha", 6, 3), ("beta", 4, 4)]
    # Scores 3 to 8 are 6 rows (2 cut at each end); lengths of at most 8 are 9 rows (1 cut at the top).
    score, lengths = answers[2]["columns"]["quality.score"], answers[2]["columns"][LENGTHS]
    assert (score["alone"], score["cut_bottom"], score["cut_top"]) == (6, 2, 2) and (lengths["alone"], lengths["cut_bottom"], lengths["cut_top"]) == (9, 0, 1)
    # Of the rows the length keeps (all but row 6), the score cuts rows 1, 2, 9 and 10; of rows 3 to 8, the length cuts row 6.
    assert score["cut_after_others"] == 4 and lengths["cut_after_others"] == 1
    assert answers[3]["columns"]["lengths.source_is_empty"]["alone"] == 8 and answers[3]["columns"]["quality.longer_side"]["alone"] == 7
    assert answers[4]["columns"]["quality.source_is_empty"]["alone"] == 2
    assert "alone" not in answers[1]["columns"][LENGTHS]  # a column without a condition


def test_rows_without_a_value_are_cut_as_the_pipeline_cuts_them():
    scores = [float("nan")] + [float(score) for score in range(2, 11)]
    pipeline = made_up_scored_pipeline(rows_with_quality=[(1, 1), (1, 2), (1, 3), (2, 1)], values={"score": scores})
    page = StepPage(pipeline, "quality")
    described = page.describe()
    # 'quality' has four rows; the first of them holds a score that is not a number: it is not a slider stop
    assert described["columns"][0]["grid"] == [2.0, 3.0, 7.0]
    conditions = [{"column": "quality.score", "at_least": 2.0}]
    answer = page.evaluate(conditions=conditions)
    # Of the four rows with a value, row 1 is not a number and fails; rows 2, 3 and 7 pass. Six rows have no value.
    assert kept_lines(page, conditions=conditions) == [2, 3, 7]
    assert (answer["kept"], answer["cut"], answer["without_value"]) == (3, 7, 6) and answer["yaml"].endswith("\nmissing: drop")
    score = answer["columns"]["quality.score"]
    assert (score["alone"], score["with_value"], score["cut_bottom"]) == (3, 4, 0) and sum(of_bars(score, "all")) == 3  # not a number: in no bar
    from_pipeline, summary = kept_by_the_pipeline(pipeline, answer["yaml"])
    assert from_pipeline == [2, 3, 7] and summary.rows_without_value == 6
    # A row without a value is cut whatever stands in its place: a whole number or a flag has no "not a number".
    # The four rows with a value have the lengths 5 3 8 4 and none has an empty source, so each condition keeps all four.
    for condition in ({"column": "quality.source_characters", "at_most": 8}, {"column": "quality.source_is_empty", "equals": False},
                      {"column": "quality.source_characters", "at_least": 0}):
        assert kept_lines(page, conditions=[condition]) == [1, 2, 3, 7], condition
        answer_of_this = page.evaluate(conditions=[condition])
        assert (answer_of_this["kept"], answer_of_this["without_value"]) == (4, 6)
        assert kept_by_the_pipeline(pipeline, answer_of_this["yaml"])[0] == [1, 2, 3, 7]
    # In the list of cut rows, a value that is not a number and a missing value read as nothing; rows without a value come last.
    listed = page.rows(conditions=conditions, which="cut", sort="quality.score")
    assert listed["matching"] == 7 and listed["rows"][0]["values"]["quality.score"] is None and listed["rows"][0]["values"]["quality.longer_side"] == "source"
    assert listed_lines(listed) == [1, 4, 5, 6, 8, 9, 10] and listed["rows"][1]["values"]["quality.longer_side"] is None
    # With no condition, every row is kept, also those without a value; a flag's and a label's bars count the rows with a value.
    answer = page.evaluate()
    assert answer["kept"] == 10 and of_bars(answer["columns"]["quality.source_is_empty"], "all") == [4, 0]
    assert described["columns"][2]["labels"] == ["source", "equal", "target"] and of_bars(answer["columns"]["quality.longer_side"], "all") == [2, 1, 1]


def test_datasets_can_be_selected():
    pipeline = made_up_scored_pipeline()
    page = both_steps(pipeline)
    assert kept_lines(page, datasets=["beta"]) == [7, 8, 9, 10] and page.evaluate(datasets=["beta"])["rows"] == 4
    # alpha is rows 1 to 6: the scores 4, 5 and 6 pass.
    alpha = page.evaluate(datasets=["alpha"], conditions=[AT_LEAST_4])
    assert kept_lines(page, datasets=["alpha"], conditions=[AT_LEAST_4]) == [4, 5, 6]
    assert (alpha["rows"], alpha["kept"], alpha["cut"]) == (6, 3, 3) and alpha["columns"]["quality.score"]["alone"] == 3
    assert alpha["datasets"] == [{"name": "alpha", "rows": 6, "selected": True, "kept": 3}, {"name": "beta", "rows": 4, "selected": False, "kept": 0}]
    # The rows are those the pipeline's filter keeps, of the selected corpus.
    from_pipeline, _ = kept_by_the_pipeline(pipeline, alpha["yaml"])
    assert [line for line in from_pipeline if line <= 6] == [4, 5, 6]
    # beta holds the scores 7 to 10: a score of at least 4 cuts none of its rows.
    beta = page.evaluate(datasets=["beta"], conditions=[AT_LEAST_4])
    assert (beta["rows"], beta["kept"], beta["cut"]) == (4, 4, 0) and beta["columns"]["quality.score"]["alone"] == 4
    # beta: lengths 4 8 1 7 and scores 7 8 9 10. At most 5 characters: rows 7 and 9; a score of at least 8: rows 8 9 10.
    two = [AT_MOST_5, {"column": "quality.score", "at_least": 8.0}]
    answer = page.evaluate(datasets=["beta"], conditions=two)
    assert kept_lines(page, datasets=["beta"], conditions=two) == [9] and (answer["kept"], answer["cut"]) == (1, 3)
    assert answer["columns"][LENGTHS]["alone"] == 2 and answer["columns"]["quality.score"]["alone"] == 3
    # The chart of the lengths: all rows of beta per bar (1, 4, 7 and 8 characters), those a score of at least 8 keeps
    # (rows 8 9 10), and those both keep (row 9). It ends at 8 characters: beta has no longer source.
    lengths = answer["columns"][LENGTHS]
    assert of_bars(lengths, "all") == [1, 0, 0, 1, 0, 0, 1, 1] and of_bars(lengths, "kept_by_others") == [1, 0, 0, 0, 0, 0, 1, 1]
    assert of_bars(lengths, "kept") == [1, 0, 0, 0, 0, 0, 0, 0]
    assert listed_lines(page.rows(datasets=["beta"], conditions=two, which="cut", sort="quality.score")) == [7, 8, 10]
    nothing = page.evaluate(datasets=[], conditions=[AT_LEAST_4])
    assert (nothing["rows"], nothing["kept"], nothing["cut"]) == (0, 0, 0) and kept_lines(page, datasets=[], conditions=[AT_LEAST_4]) == []
    # Datasets and a row list together: of lengths/short (rows 1 2 5 7 9), beta has rows 7 and 9.
    filtering.run_filter(pipeline, "lengths", "short")
    assert kept_lines(page, rows="lengths/short", datasets=["beta"]) == [7, 9]
    assert page.evaluate("lengths/short", ["beta"], [AT_LEAST_4])["datasets"][1] == {"name": "beta", "rows": 2, "selected": True, "kept": 2}


def test_conditions_change_what_the_other_columns_show():
    page = both_steps()
    one = page.evaluate(conditions=[AT_LEAST_4])["columns"]
    # The chart of the lengths shows the rows that the condition on the score keeps: rows 4 to 10 with the lengths 8 2 9 4 8 1 7.
    assert of_bars(one[LENGTHS], "all") == [1, 1, 1, 1, 1, 0, 1, 3, 1] and of_bars(one[LENGTHS], "kept_by_others") == [1, 1, 0, 1, 0, 0, 1, 2, 1]
    assert of_bars(one[LENGTHS], "kept") == of_bars(one[LENGTHS], "kept_by_others")  # the lengths have no condition of their own
    # The chart of the other step's score zooms to the scores 4 to 10 that the condition keeps: 60 bars of 45 fine bins.
    # They would run past the score 10, so they start earlier, at 1 + 1,300 * 9 / 4,000 = 3.925; the scores 1 to 3 are below.
    other = one["lengths.score"]["bars"]
    assert [bar["kind"] for bar in other] == ["below"] + ["range"] * 60 and other[1]["from"] == 3.925 and other[-1]["to"] == 10.0
    assert (other[0]["all"], other[0]["kept_by_others"]) == (3, 0) and all(bar["slots"][1] - bar["slots"][0] == 44 for bar in other[1:])
    # A column's own condition does not change what the others keep of its bars; what all keep is what it keeps: 7 rows.
    score = one["quality.score"]
    assert of_bars(score, "kept_by_others") == of_bars(score, "all") and sum(of_bars(score, "all")) == 10 and sum(of_bars(score, "kept")) == 7
    both = page.evaluate(conditions=[AT_LEAST_4, AT_MOST_5])
    assert kept_lines(page, conditions=[AT_LEAST_4, AT_MOST_5]) == [5, 7, 9] and (both["kept"], both["cut"]) == (3, 7)
    columns = both["columns"]
    # The chart of the score shows the rows of at most 5 characters (scores 1 2 5 7 9), and zooms to them: its bars end
    # past 9 and before 10, and the bar at the end above holds the score 10 (row 10, which the length cuts).
    score = columns["quality.score"]
    assert sum(of_bars(score, "kept_by_others")) == 5 and sum(of_bars(score, "kept")) == 3 and sum(of_bars(score, "all")) == 10
    assert score["bars"][-1]["kind"] == "above" and (score["bars"][-1]["all"], score["bars"][-1]["kept_by_others"]) == (1, 0)
    assert 9 < score["bars"][-2]["to"] < 10 and score["bars"][0]["from"] == 1.0
    assert of_bars(columns[LENGTHS], "kept_by_others") == [1, 1, 0, 1, 0, 0, 1, 2, 1] and of_bars(columns[LENGTHS], "kept") == [1, 1, 0, 1, 0, 0, 0, 0, 0]
    # What each condition cuts of the rows the other keeps: the score cuts rows 1 and 2 of (1 2 5 7 9); the length
    # cuts rows 4, 6, 8 and 10 of (4 to 10).
    assert (columns["quality.score"]["alone"], columns["quality.score"]["cut_after_others"]) == (7, 2)
    assert (columns[LENGTHS]["alone"], columns[LENGTHS]["cut_after_others"]) == (5, 4)
    # What each cuts at its ends, alone: the scores 1 2 3 (row 4, with the score 4 itself, is cut by the length only);
    # the lengths 8 8 9 8 7 (row 1, with 5 characters, is cut by the score only).
    assert (columns["quality.score"]["cut_bottom"], columns["quality.score"]["cut_top"]) == (3, 0)
    assert (columns[LENGTHS]["cut_bottom"], columns[LENGTHS]["cut_top"]) == (0, 5)
    # A flag and a label without a condition show the rows both conditions keep, 5, 7 and 9: an empty source for 5
    # and 9; target, equal, target.
    assert of_bars(columns["quality.source_is_empty"], "all") == [8, 2] and of_bars(columns["quality.source_is_empty"], "kept_by_others") == [1, 2]
    assert of_bars(columns["quality.longer_side"], "all") == [5, 3, 2] and of_bars(columns["quality.longer_side"], "kept_by_others") == [0, 2, 1]
    # Two conditions on one column count as that column's: lengths of 3 to 8 keep the rows 1 2 3 4 7 8 10.
    between = [{"column": LENGTHS, "at_least": 3}, {"column": LENGTHS, "at_most": 8}]
    answer = page.evaluate(conditions=between)
    assert kept_lines(page, conditions=between) == [1, 2, 3, 4, 7, 8, 10]
    lengths = answer["columns"][LENGTHS]
    assert (lengths["alone"], lengths["cut_bottom"], lengths["cut_top"]) == (7, 2, 1) and of_bars(lengths, "kept_by_others") == of_bars(lengths, "all")
    assert of_bars(lengths, "kept") == [0, 0, 1, 1, 1, 0, 1, 3, 0]  # the lengths 3 to 8
    assert answer["yaml"] == "keep:\n  - {column: lengths.source_characters, at_least: 3}\n  - {column: lengths.source_characters, at_most: 8}"


# ----------------------------------------------------------------------------------------------
# Rows, bars and quantiles
# ----------------------------------------------------------------------------------------------


def test_first_rows_in_sorted_order():
    nan = float("nan")
    ranks = np.array([5.0, 2.0, nan, 2.0, 9.0, 1.0, 2.0, nan])
    assert report_engine.first_sorted(ranks, 3, False).tolist() == [5, 1, 3]  # 1, then the first two of the three 2s
    assert report_engine.first_sorted(ranks, 4, False).tolist() == [5, 1, 3, 6]
    assert report_engine.first_sorted(ranks, 3, True).tolist() == [4, 0, 1]  # 9, 5, then the first 2
    assert report_engine.first_sorted(ranks, 8, False).tolist() == [5, 1, 3, 6, 0, 4, 2, 7]  # values that are not numbers last, in order
    assert report_engine.first_sorted(ranks, 100, True).tolist() == [4, 0, 1, 3, 6, 5, 2, 7]
    assert report_engine.first_sorted(ranks, 0, False).tolist() == [] and report_engine.first_sorted(np.zeros(0), 5, False).tolist() == []
    # Many equal values (a flag): the first of them in the rows' order, as a full sort would give.
    flags = np.array([0.0, 1.0] * 500)
    assert report_engine.first_sorted(flags, 4, True).tolist() == [1, 3, 5, 7] and report_engine.first_sorted(flags, 3, False).tolist() == [0, 2, 4]
    rng = np.random.default_rng(0)
    values = rng.integers(0, 50, size=5000).astype(np.float64)
    assert report_engine.first_sorted(values, 200, False).tolist() == np.argsort(values, kind="stable")[:200].tolist()
    assert report_engine.first_sorted(values, 200, True).tolist() == np.argsort(-values, kind="stable")[:200].tolist()


def test_rows_are_listed_sorted_with_their_text():
    pipeline = made_up_scored_pipeline(rows_with_quality=MADE_UP_ROWS[:8])  # rows 9 and 10 have no quality score
    page = both_steps(pipeline)
    cut_short = [{"column": LENGTHS, "at_least": 4}]  # cuts the lengths 3, 2 and 1: rows 2, 5 and 9

    def lines(**arguments):
        return listed_lines(page.rows(conditions=arguments.pop("conditions", cut_short), **arguments))

    assert lines(which="cut", sort="lengths.score") == [2, 5, 9] and lines(which="cut", sort="lengths.score", descending=True) == [9, 5, 2]
    assert lines(which="cut") == [2, 5, 9]  # without a column: the rows' order
    # kept rows by length, longest first: 9 (row 6), then the three rows of length 8 in row order (3, 4, 8)
    assert lines(which="kept", sort=LENGTHS, descending=True, limit=4) == [6, 3, 4, 8]
    # sorted by a column in which row 9 has no value: it comes last, whichever the direction
    assert lines(which="cut", sort="quality.score", descending=True) == [5, 2, 9] and lines(which="cut", sort="quality.score") == [2, 5, 9]
    assert lines(conditions=[], which="kept", sort="lengths.source_is_empty", descending=True, limit=3) == [5, 9, 1]  # true before false, then row order
    assert lines(conditions=[], which="kept", sort="quality.longer_side", limit=4) == [1, 3, 6, 8]  # the most frequent label first
    listed = page.rows(conditions=cut_short, which="kept", sort=LENGTHS, limit=2)
    assert listed["matching"] == 7 and len(listed["rows"]) == 2
    # A row carries where it is from, its values, what cut it, and both sides of its text.
    first = page.rows(conditions=cut_short, which="cut", sort="lengths.score")["rows"][0]
    assert (first["corpus"], first["file_id"], first["line"], first["cut_by"]) == ("alpha", 1, 2, [LENGTHS])
    assert first["values"] == {
        "quality.score": 2.0, "quality.source_characters": 3, "quality.longer_side": "target", "quality.source_is_empty": False,
        "lengths.score": 2.0, LENGTHS: 3, "lengths.longer_side": "target", "lengths.source_is_empty": False,
    }
    assert (first["source"], first["target"]) == (made_up_source(1, 2), made_up_target(1, 2))
    for row in page.rows(which="kept", conditions=[])["rows"]:
        assert (row["source"], row["target"]) == (made_up_source(row["file_id"], row["line"]), made_up_target(row["file_id"], row["line"]))
    assert listed_lines(page.rows(which="kept", conditions=[])) == list(range(1, 11))
    # The rows that only one column cuts. With a score of at least 4 and at most 5 characters, only the length
    # cuts rows 4, 6 and 8 (lengths 8 9 8); only the score cuts rows 1 and 2, and row 9, which has no score;
    # rows 3 and 10 are cut by both (row 10 has 7 characters and no score).
    two = [AT_LEAST_4, AT_MOST_5]
    assert lines(conditions=two, which="only", only=LENGTHS, sort=LENGTHS) == [4, 8, 6]
    assert lines(conditions=two, which="only", only="quality.score", sort="quality.score") == [1, 2, 9]
    assert lines(conditions=two, which="only", only="quality.longer_side") == []  # a column without a condition cuts nothing
    cut = {MADE_UP_ROWS.index((row["file_id"], row["line"])) + 1: row["cut_by"] for row in page.rows(conditions=two, which="cut")["rows"]}
    assert cut == {1: ["quality.score"], 2: ["quality.score"], 3: ["quality.score", LENGTHS], 4: [LENGTHS], 6: [LENGTHS], 8: [LENGTHS],
                   9: ["quality.score"], 10: ["quality.score", LENGTHS]}
    assert len(page.rows(which="kept", conditions=[], limit=100_000)["rows"]) == 10  # never more than ROWS_LISTED, here all ten


def test_rows_are_listed_page_by_page():
    page = both_steps()
    every = dict(which="kept", conditions=[], sort=LENGTHS, descending=True)
    # by length, longest first: 9 (row 6), 8 (rows 3 4 8), 7 (row 10), 5 (row 1), 4 (row 7), 3 (row 2), 2 (row 5), 1 (row 9)
    in_order = [6, 3, 4, 8, 10, 1, 7, 2, 5, 9]
    assert listed_lines(page.rows(**every)) == in_order
    pages = [page.rows(**every, offset=offset, limit=3) for offset in (0, 3, 6, 9)]
    assert [listed_lines(one) for one in pages] == [in_order[0:3], in_order[3:6], in_order[6:9], in_order[9:]]
    assert [(one["matching"], one["offset"]) for one in pages] == [(10, 0), (10, 3), (10, 6), (10, 9)]
    assert page.rows(**every, offset=10, limit=3)["rows"] == [] and page.rows(**every, offset=500, limit=3)["matching"] == 10
    assert listed_lines(page.rows(which="kept", conditions=[], offset=4, limit=3)) == [5, 6, 7]  # in the rows' order
    assert listed_lines(page.rows(which="kept", conditions=[], descending=True, offset=1, limit=3)) == [9, 8, 7]  # from the last
    assert page.rows(**every, offset=-5, limit=2)["offset"] == 0 and page.rows(**every, limit=0)["rows"] == []
    try:
        report_engine.ROWS_LISTED = 3
        assert len(page.rows(**every, limit=5)["rows"]) == 3  # never more than a page
    finally:
        report_engine.ROWS_LISTED = 200
    # Far into the rows, all of them are sorted once and the order is kept for the next pages of the same kind and sort.
    try:
        report_engine.SORTED_IN_PART_UP_TO = 3
        state = page.evaluation(None, None, [])
        assert [listed_lines(page.rows(**every, offset=offset, limit=3)) for offset in (0, 3, 6, 9)] == [in_order[0:3], in_order[3:6], in_order[6:9], in_order[9:]]
        assert list(state.orders) == [("kept", None, LENGTHS, True)]
        kept_order = state.orders[("kept", None, LENGTHS, True)]
        assert listed_lines(page.rows(**every, offset=3, limit=3)) == in_order[3:6] and state.orders[("kept", None, LENGTHS, True)] is kept_order
        ascending = listed_lines(page.rows(**{**every, "descending": False}, offset=3, limit=7))
        assert ascending == [7, 1, 10, 3, 4, 8, 6] and list(state.orders) == [("kept", None, LENGTHS, False)]  # one order per state
        # The order of the cut rows by score, highest first, against the first rows found without sorting them all.
        two = [AT_LEAST_4, AT_MOST_5]
        report_engine.SORTED_IN_PART_UP_TO = 20_000
        whole = listed_lines(page.rows(conditions=two, which="cut", sort="quality.score", descending=True))
        report_engine.SORTED_IN_PART_UP_TO = 2
        paged = sum((listed_lines(page.rows(conditions=two, which="cut", sort="quality.score", descending=True, offset=offset, limit=2)) for offset in (0, 2, 4, 6)), [])
        assert paged == whole == [10, 8, 6, 4, 3, 2, 1]
    finally:
        report_engine.SORTED_IN_PART_UP_TO = 20_000


def test_rows_of_a_bar():
    page = both_steps()
    # The bar of 8 characters (the slot 8) holds rows 3, 4 and 8; a bar of several slots holds the rows of all of them.
    assert listed_lines(page.bar(LENGTHS, [1, 3], limit=10)) == [2, 5, 9]  # the lengths 1 to 3
    everything = page.bar(LENGTHS, [8, 8])
    assert everything["rows_in_bar"] == 3 and listed_lines(everything) == [3, 4, 8]
    assert all(row["source"] == made_up_source(row["file_id"], row["line"]) for row in everything["rows"])
    two = page.bar(LENGTHS, [8, 8], limit=2)
    assert two["rows_in_bar"] == 3 and len(two["rows"]) == 2 and listed_lines(two) == listed_lines(page.bar(LENGTHS, [8, 8], limit=2))  # the same two every time
    # The rows a bar shows are those the conditions on other columns keep: the score cuts row 3.
    assert listed_lines(page.bar(LENGTHS, [8, 8], conditions=[AT_LEAST_4])) == [4, 8]
    # The column's own condition does not take rows out of its bars: "at most 5" cuts every row of this bar.
    assert listed_lines(page.bar(LENGTHS, [8, 8], conditions=[AT_LEAST_4, AT_MOST_5])) == [4, 8]
    assert listed_lines(page.bar(LENGTHS, [8, 8], datasets=["beta"])) == [8] and page.bar(LENGTHS, [6, 6])["rows"] == []  # no row has 6 characters
    assert listed_lines(page.bar("quality.source_is_empty", [1, 1])) == [5, 9] and listed_lines(page.bar("quality.longer_side", [2, 2])) == [4, 7]
    many = page.bar("quality.source_is_empty", [0, 0])
    assert many["rows_in_bar"] == 8 and len(many["rows"]) == report_engine.EXAMPLES_OF_A_BAR
    assert all(page.bar("quality.source_is_empty", [0, 0]) == many for _ in range(4))  # the same four of the eight every time


def test_quantiles_of_the_rows_the_other_conditions_keep():
    page = both_steps()
    answer = page.quantiles(LENGTHS)
    quantiles = dict(zip(answer["headings"], answer["values"]))
    # the lengths sorted: 1 2 3 4 5 7 8 8 8 9
    assert answer["rows"] == 10 and (quantiles["smallest"], quantiles["median"], quantiles["largest"], quantiles["mean"]) == (1, 6.0, 9, 5.5)
    assert answer["headings"][0] == "smallest" and answer["headings"][-2:] == ["largest", "mean"]
    # With a score of at least 4 (rows 4 to 10): the lengths 1 2 4 7 8 8 9.
    answer = page.quantiles(LENGTHS, conditions=[AT_LEAST_4])
    quantiles = dict(zip(answer["headings"], answer["values"]))
    assert answer["rows"] == 7 and quantiles["median"] == 7.0 and abs(quantiles["mean"] - 39 / 7) < 1e-9
    # The column's own condition leaves its quantiles as they are.
    assert page.quantiles(LENGTHS, conditions=[AT_MOST_5]) == page.quantiles(LENGTHS)
    assert page.quantiles(LENGTHS, datasets=["beta"])["rows"] == 4 and page.quantiles(LENGTHS, datasets=[]) == {"rows": 0, "headings": [], "values": []}


def test_text_is_read_line_by_line():
    pipeline = made_up_scored_pipeline()
    index = report_engine.TextIndex(pipeline)
    assert index.available and index.first_row.tolist() == [0, 4, 8, 10]  # three shards of 4, 4 and 2 rows
    # Any rows, in any order, also twice.
    positions = [9, 0, 4, 3, 8, 0]
    assert index.text_of(positions) == [(made_up_source(*MADE_UP_ROWS[position]), made_up_target(*MADE_UP_ROWS[position])) for position in positions]
    # A work folder pulled without the shard text: the page says so and lists rows without it.
    page = StepPage(pipeline, "lengths")
    for name in os.listdir(os.path.join(pipeline.work_folder, "shards")):
        if name.endswith((".jpn", ".zho")):
            os.remove(os.path.join(pipeline.work_folder, "shards", name))
    without = StepPage(pipeline, "lengths")
    assert without.describe()["text"] is False
    row = without.rows(which="kept")["rows"][0]
    assert "source" not in row and "target" not in row and row["line"] == 1
    assert page.evaluate() == without.evaluate()  # the numbers need no text


def number_column(values, present=None):
    values = np.asarray(values)
    present = np.ones(values.size, dtype=bool) if present is None else present
    column = report_engine.ColumnData("made_up.number", "made_up", "number", "a made-up number", "number", values, present, present)
    report_engine._number_column(column)
    return column


def test_the_fine_bins_of_a_number():
    # 2,000 rows at 0, one at 0.5, 2,000 at 1: 4,000 fine bins from 0 to 1. A value on an edge belongs to the bin that
    # starts there (0.5 starts the bin 2,001), the last edge to the last bin; the slot 0 is below the bins, 4,001 above.
    values = np.array([0.0] * 2000 + [0.5] + [1.0] * 2000 + [float("nan"), 0.25], dtype=np.float32)
    present = np.ones(values.size, dtype=bool)
    present[-1] = False  # the last row has no value
    column = number_column(values, present)
    assert column.slots == 4002 and (column.fine_edges[0], column.fine_edges[2000], column.fine_edges[-1]) == (0.0, 0.5, 1.0)
    assert (column.slot_of_row[0], column.slot_of_row[2000], column.slot_of_row[2001], column.slot_of_row[4000]) == (1, 2001, 4000, 4000)
    assert column.slot_of_row[-2] == -1 and column.slot_of_row[-1] == -1  # not a number, and no value: in no slot
    assert not column.usable[-2] and column.present[-2] and column.grid.tolist() == [0.0, 0.5, 1.0] and (column.minimum, column.maximum) == (0.0, 1.0)
    # Any numbers: the rows per fine bin are what numpy's histogram counts for the same edges; the rest are below or above.
    numbers = np.random.default_rng(0).normal(size=20_000).astype(np.float32)
    column = number_column(numbers)
    counts = np.bincount(column.slot_of_row, minlength=column.slots)
    edges = column.fine_edges
    assert np.array_equal(counts[1:-1], np.histogram(numbers, bins=edges)[0])
    assert counts[0] == (numbers < edges[0]).sum() and counts[-1] == (numbers > edges[-1]).sum() and 0 < counts[0] + counts[-1] <= 6
    # Whole numbers: edges halfway between them; a fine bin per value while there are at most 4,000 of them.
    column = number_column(np.array([5, 3, 8, 8, 2, 9, 4, 8, 1, 7], dtype=np.int32))
    assert column.slot_of_row.tolist() == [5, 3, 8, 8, 2, 9, 4, 8, 1, 7] and column.fine_edges.tolist() == [n + 0.5 for n in range(10)]
    # 1 to 100,000: the 0.01 % at each end (10 rows) go below and above; the bins in between hold 25 values each.
    column = number_column(np.arange(1, 100_001, dtype=np.int32))
    assert column.fine_edges[0] == 10.5 and set(np.diff(column.fine_edges).tolist()) == {25.0} and column.fine_edges[-1] >= 99_990.5
    counts = np.bincount(column.slot_of_row, minlength=column.slots)
    assert counts[0] == 10 and set(counts[1:-2].tolist()) == {25} and counts.sum() == 100_000


def test_the_bars_of_a_chart():
    # 100 rows of every whole number from 1 to 1,000, and 5 outliers of a million (0.005 % of the rows): one fine bin per
    # number, and the outliers above the bins.
    values = np.concatenate((np.repeat(np.arange(1, 1001), 100), np.full(5, 1_000_000))).astype(np.int32)
    column = number_column(values)
    assert column.fine_edges.tolist()[:2] == [0.5, 1.5] and column.fine_edges[-1] == 1000.5
    every = np.bincount(column.slot_of_row, minlength=column.slots)
    bars = report_engine.chart_bars(column, every, every, every)
    # The chart covers the central 98 %: 1 % of 100,005 rows is 1,000.05, so the numbers 1 to 10 (1,000 rows) go below
    # and the chart starts at 11; it covers up to 991 (99,100 rows). 981 numbers in 58 bars of 17, from 11 to 996.
    assert [bar["kind"] for bar in bars] == ["below"] + ["range"] * 58 + ["above"]
    below, first, last, above = bars[0], bars[1], bars[-2], bars[-1]
    assert (below["from"], below["to"], below["slots"], below["all"]) == (1, 10.5, [0, 10], 1000)
    assert (first["from"], first["to"], first["slots"], first["all"]) == (10.5, 27.5, [11, 27], 1700)
    assert (last["from"], last["to"], last["all"]) == (979.5, 996.5, 1700) and all(bar["to"] - bar["from"] == 17 for bar in bars[1:-1])
    assert (above["from"], above["to"], above["slots"], above["all"]) == (996.5, 1_000_000, [997, 1001], 405)  # 997 to 1,000, and the outliers
    assert sum(bar["all"] for bar in bars) == 100_005  # every row in one bar
    # The other conditions keep only the numbers up to 100 (10,000 rows): the chart zooms to them. 1 % is 100 rows, so
    # the number 1 goes below, and the chart covers 2 to 99 in 49 bars of 2. All rows still count in every bar.
    kept = every.copy()
    kept[101:] = 0
    bars = report_engine.chart_bars(column, every, kept, kept)
    assert [bar["kind"] for bar in bars] == ["below"] + ["range"] * 49 + ["above"]
    assert (bars[1]["from"], bars[-2]["to"], bars[1]["to"] - bars[1]["from"]) == (1.5, 99.5, 2)
    assert (bars[0]["all"], bars[0]["kept_by_others"]) == (100, 100) and (bars[-1]["all"], bars[-1]["kept_by_others"]) == (100_005 - 100 - 9800, 100)
    # No row is kept by the others: the chart covers all rows, as it does with no condition. A bar at an end holds a row, or is left out.
    on_all_rows = [bar["slots"] for bar in report_engine.chart_bars(column, every, every, every)]
    assert [bar["slots"] for bar in report_engine.chart_bars(column, every, every * 0, every * 0)] == on_all_rows and len(on_all_rows) == 60
    middle = np.zeros_like(every)
    middle[500:502] = 100  # only the numbers 500 and 501: two bars, and nothing at the ends
    assert [(bar["kind"], bar["all"]) for bar in report_engine.chart_bars(column, middle, middle, middle)] == [("range", 100), ("range", 100)]
    # Few fine bins left past the range: the bars start earlier, or what does not fill a bar goes to the bar above.
    floats = number_column(np.linspace(0, 1, 10_000).astype(np.float32))
    every = np.bincount(floats.slot_of_row, minlength=floats.slots)
    bars = report_engine.chart_bars(floats, every, every, every)
    widths = {round(bar["to"] - bar["from"], 9) for bar in bars if bar["kind"] == "range"}
    assert len(widths) == 1 and len([bar for bar in bars if bar["kind"] == "range"]) <= report_engine.CHART_BARS
    assert sum(bar["all"] for bar in bars) == 10_000 and all(bar["slots"][0] <= bar["slots"][1] for bar in bars)
    # A number without any value has no bars.
    nothing = number_column(np.array([np.nan, np.nan], dtype=np.float32))
    assert report_engine.chart_bars(nothing, np.zeros(nothing.slots, dtype=np.int64), np.zeros(nothing.slots, dtype=np.int64), np.zeros(nothing.slots, dtype=np.int64)) == []


def test_a_label_with_many_values():
    # 35 made-up values; value n occurs n + 1 times. The 30 most frequent are named, the other five are one entry.
    values = np.array([f"made-up-{n:02d}" for n in range(35) for _ in range(n + 1)] + [None], dtype=object)
    present = np.ones(values.size, dtype=bool)
    present[-1] = False
    column = report_engine.ColumnData("made_up.label", "made_up", "label", "a made-up label", LABEL, values, present, present)
    report_engine._label_column(column)
    assert column.labels[:3] == ["made-up-34", "made-up-33", "made-up-32"] and column.labels[-2:] == ["made-up-05", "(other values)"]
    assert (column.named_labels, column.slots, len(column.labels)) == (30, 31, 31)
    counts = np.bincount(column.slot_of_row[present], minlength=31)
    assert counts[0] == 35 and counts[29] == 6 and counts[30] == 1 + 2 + 3 + 4 + 5 and column.slot_of_row[-1] == -1


def test_requests_that_cannot_be_answered():
    pipeline = made_up_scored_pipeline()
    expect_error(EngineError, lambda: StepPage(pipeline, "no_such_step"), "has no step 'no_such_step'. Its steps: lengths, quality.")
    expect_error(EngineError, lambda: StepPage(pipeline, "lengths", ["no_such_step"]), "has no step 'no_such_step'")
    page = both_steps(pipeline)
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.no_such_column", "at_least": 1}]), "The page has no column 'quality.no_such_column'.")
    expect_error(EngineError, lambda: page.evaluate(datasets=["alpha", "gamma"]), "has no dataset ['gamma']")
    expect_error(EngineError, lambda: page.evaluate("lengths/short"), "has not been run")  # the row list does not exist
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.source_is_empty", "at_least": 1}]), "is a flag: its conditions are equals")
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.score", "equals": 3}]), "is a number: its conditions are at_least, at_most")
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.score", "at_least": "4"}]), "expected a number")
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.score"}]), "its conditions are")
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.source_is_empty", "equals": "yes"}]), "expected true or false")
    expect_error(EngineError, lambda: page.evaluate(conditions=[{"column": "quality.longer_side", "in": ["source", "sideways"]}]), "['sideways'] is not among its values")
    expect_error(EngineError, lambda: page.rows(which="some"), "expected cut, kept or only")
    expect_error(EngineError, lambda: page.rows(sort="quality.no_such_column"), "has no column")
    expect_error(EngineError, lambda: page.rows(which="only", only=None), "has no column")
    expect_error(EngineError, lambda: page.bar(LENGTHS, [9, 11]), "has no bar of the slots [9, 11]")
    expect_error(EngineError, lambda: page.bar(LENGTHS, [3, 2]), "has no bar of the slots")
    expect_error(EngineError, lambda: page.bar("quality.no_such_column", [0, 0]), "has no column")
    expect_error(EngineError, lambda: page.quantiles("quality.longer_side"), "has no number column")


def test_a_state_is_evaluated_once():
    page = both_steps()
    first = page.evaluation(None, None, [AT_LEAST_4])
    assert page.evaluation(None, None, [AT_LEAST_4]) is first and page.evaluation(None, ["alpha", "beta"], [AT_LEAST_4]) is not first
    assert page.evaluation(None, ["beta", "alpha"], [AT_LEAST_4]) is page.evaluation(None, ["alpha", "beta"], [AT_LEAST_4])  # the order of datasets does not matter
    for threshold in range(1, 8):  # more states than are kept: the oldest are dropped
        page.evaluation(None, None, [{"column": "quality.score", "at_least": float(threshold)}])
    assert len(page._evaluations) == report_engine.EVALUATIONS_KEPT and page.evaluation(None, None, [AT_LEAST_4]) is not first
    shutil.rmtree(page.work_folder.root)  # everything a page answers with is in memory, but for the text
    assert page.evaluate(conditions=[AT_LEAST_4, AT_MOST_5])["kept"] == 3


if __name__ == "__main__":
    run_tests(globals())
