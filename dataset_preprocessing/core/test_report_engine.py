"""Tests for core/report_engine.py: what the pages of the report server are answered with.

Ten made-up rows with known values (``testing_support.MADE_UP_VALUES``), in ingest order:

    row                 1  2  3  4  5  6  7  8  9  10
    score               1  2  3  4  5  6  7  8  9  10
    source_characters   5  3  8  8  2  9  4  8  1  7
    source_is_empty     -  -  -  -  T  -  -  -  T  -
    longer_side         source target source equal target source equal source target source

Rows 1 to 6 are lines 1 to 6 of the corpus ``alpha`` (file 1), rows 7 to 10 lines 1 to 4 of ``beta``
(file 2), in three shards. Both steps, ``lengths`` and ``quality``, hold these columns. ``lengths``
has one filter in the pipeline yaml, ``short``: a source of at most 5 characters (rows 1, 2, 5, 7, 9).
A page may hold several steps: the columns of each are then named ``<step>.<column>``.

The engine counts on all rows, so every expected number here is worked out by hand from the table,
and the rows it keeps are compared with those the pipeline's own filter keeps.
Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_report_engine.py
"""

import os
import sys
import tempfile

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, report_engine, rows  # noqa: E402
from dataset_preprocessing.core.config import step_folder  # noqa: E402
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

AT_LEAST_4 = {"column": "quality.score", "at_least": 4.0}  # keeps rows 4 to 10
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
    # Few distinct values: each is a stop.
    few = np.array([1, 1, 2, 2, 2, 5], dtype=np.int32)
    assert report_engine.candidate_thresholds(few).tolist() == [1, 2, 5]
    # Many distinct values, 1 to 100,000: stops at even ranks, with extra ones close to each end.
    grid = report_engine.candidate_thresholds(np.arange(1, 100_001, dtype=np.int32))
    assert grid[0] == 1 and grid[-1] == 100_000 and np.all(np.diff(grid) > 0)
    assert 150 < grid.size <= report_engine.GRID_POINTS + 1 + 2 * len(report_engine.TAIL_SHARES)
    assert {2, 51, 501, 99_500, 99_950, 99_999} <= set(grid.tolist())  # 0.001 %, 0.05 %, 0.5 % of the rows from each end
    # Up to 2,000 distinct values, all are offered (a length in characters); one more and the ranks are used.
    assert report_engine.candidate_thresholds(np.repeat(np.arange(2000), 3)).size == 2000
    assert report_engine.candidate_thresholds(np.repeat(np.arange(2001), 3)).size < 300
    assert report_engine.candidate_thresholds(np.zeros(0, dtype=np.float32)).size == 0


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
        {"name": "quality/upper", "step": "quality", "conditions": [{"column": "quality.score", "at_least": 4.0}], "left_out": []},
        {"name": "quality/wordy", "step": "quality", "conditions": [
            {"column": LENGTHS, "at_least": 3}, {"column": LENGTHS, "at_most": 6},
            {"column": "quality.source_is_empty", "equals": False}, {"column": "quality.longer_side", "in": ["source", "equal"]},
        ], "left_out": []},
        {"name": "quality/odd", "step": "quality", "conditions": [{"column": "quality.longer_side", "in": ["target"]}],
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
    assert described["presets"][1] == {"name": "lengths/scored", "step": "lengths", "conditions": [{"column": LENGTHS, "at_most": 8}], "left_out": ["quality.score has no values yet"]}
    expect_error(EngineError, lambda: StepPage(no_quality, "quality"), "has no values yet. Run its compute first.")

    # A step whose filter is its own code (as de-duplication's will be) cannot be shown as conditions.
    steps_dir = tempfile.mkdtemp(prefix="steps_")
    os.makedirs(os.path.join(steps_dir, "fake_score"))
    with open(os.path.join(step_folder("fake_score"), "step.py"), encoding="utf-8") as handle:
        source = handle.read() + "\n\ndef _own_filter(self, table, filter_config):\n    raise NotImplementedError\n\n\nFakeScoreStep.filter = _own_filter\n"
    with open(os.path.join(steps_dir, "fake_score", "step.py"), "w", encoding="utf-8") as handle:
        handle.write(source)
    own = StepPage(made_up_scored_pipeline(), "lengths", steps_dir=steps_dir).describe()["presets"]
    assert own == [{"name": "lengths/short", "step": "lengths", "conditions": [], "left_out": ["this step decides which rows to keep in its own way"]}]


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


def test_the_row_lists_a_page_offers():
    # A step has values for the rows of its input and for no others. quality was asked for the rows of lengths/short,
    # so its page is not offered "all", though one of its filters reads all rows.
    filters = {"good": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 4}]},
               "any": {"input": "all", "keep": [{"column": "score", "at_least": 1}]}}
    pipeline = made_up_scored_pipeline(filters, quality_step={"input": "lengths/short"})
    filtering.run_filter(pipeline, "lengths", "short")
    assert StepPage(pipeline, "quality").row_lists() == ["lengths/short"] and StepPage(pipeline, "quality").default_rows() == "lengths/short"
    # lengths was asked for all rows: "all", then the input of its filter (the same).
    assert StepPage(pipeline, "lengths").row_lists() == ["all"]
    # Both on one page: not every step was asked for all rows, so "all" is not offered.
    assert StepPage(pipeline, "lengths", also=["quality"]).row_lists() == ["lengths/short"]
    # With quality asked for all rows, its filters' inputs are offered after "all", once they exist.
    on_all = made_up_scored_pipeline(filters)
    assert StepPage(on_all, "quality").row_lists() == ["all"]  # lengths/short has not been run
    filtering.run_filter(on_all, "lengths", "short")
    assert StepPage(on_all, "quality").row_lists() == ["all", "lengths/short"]
    assert StepPage(on_all, "quality").default_rows() == "all"  # its two filters read different row lists: the step's input


def test_several_steps_on_one_page():
    # quality/good reads what lengths/short keeps (rows 1 2 5 7 9, scores 1 2 5 7 9) and keeps a score of at least 4.
    filters = {"good": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 4}]}}
    pipeline = made_up_scored_pipeline(filters)
    filtering.run_filter(pipeline, "lengths", "short")
    summary = filtering.run_filter(pipeline, "quality", "good")
    page = StepPage(pipeline, "lengths", also=["quality"])
    described = page.describe()
    assert (described["step"], described["also"]) == ("lengths", ["quality"])
    assert described["steps"] == [{"name": "lengths", "has_values": True}, {"name": "quality", "has_values": True}]
    # The columns of the page's own step, then those of the other; and the filters of both, each with its step.
    names = ["score", "source_characters", "longer_side", "source_is_empty"]
    assert [column["name"] for column in described["columns"]] == [f"lengths.{name}" for name in names] + [f"quality.{name}" for name in names]
    assert [(preset["name"], preset["step"]) for preset in described["presets"]] == [("lengths/short", "lengths"), ("quality/good", "quality")]
    # It opens on the row list of the more restricted step: lengths opens on all rows (10), quality on lengths/short (5).
    assert described["row_lists"] == ["all", "lengths/short"] and (described["rows"], described["rows_in"]) == ("lengths/short", 5)
    # The conditions of both filters, on all rows, keep the rows the pipeline's two filters keep one after the other: 5 7 9.
    conditions = [condition for preset in described["presets"] for condition in preset["conditions"]]
    assert conditions == [{"column": LENGTHS, "at_most": 5}, {"column": "quality.score", "at_least": 4.0}]
    assert np.array_equal(page.kept_keys(rows="all", conditions=conditions), rows.read_row_list(summary.row_list_path))
    assert kept_lines(page, rows="all", conditions=conditions) == [5, 7, 9]
    # They are written as one keep: list with the steps in the column names; as one filter of the pipeline it keeps the same rows.
    answer = page.evaluate(rows="all", conditions=conditions)
    assert answer["yaml"] == "keep:\n  - {column: lengths.source_characters, at_most: 5}\n  - {column: quality.score, at_least: 4}"
    assert kept_by_the_pipeline(pipeline, answer["yaml"])[0] == [5, 7, 9]

    # The page's own step named again among the others, or the others in another order: the same page.
    assert StepPage(pipeline, "lengths", also=["lengths"]).describe()["also"] == []
    assert [step.name for step in StepPage(pipeline, "quality", also=["lengths"]).shown] == ["quality", "lengths"]
    # A step without values cannot be added, and the page of the other step says it has none; nor can a step the pipeline does not have.
    no_quality = made_up_scored_pipeline(rows_with_quality=[])
    expect_error(EngineError, lambda: StepPage(no_quality, "lengths", also=["quality"]), "Step 'quality'", "has no values yet")
    assert StepPage(no_quality, "lengths").describe()["steps"] == [{"name": "lengths", "has_values": True}, {"name": "quality", "has_values": False}]
    expect_error(EngineError, lambda: StepPage(pipeline, "lengths", also=["absent"]), "has no step 'absent'")


# ----------------------------------------------------------------------------------------------
# Conditions: against the pipeline's own filter, and by hand
# ----------------------------------------------------------------------------------------------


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


if __name__ == "__main__":
    run_tests(globals())
