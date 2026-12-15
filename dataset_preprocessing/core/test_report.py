"""Tests for core/report.py: the statistics and the chart pictures a report is made of
(features/17_dataset_preprocessing, todo D2 and S).

Made-up numbers with values worked out by hand. The report job is tested here too; the pages in test_report_engine.py and test_report_server.py.
Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_report.py
"""

import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, report, report_engine, store  # noqa: E402
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR  # noqa: E402
from dataset_preprocessing.core.testing_support import made_up_scored_pipeline, run_tests  # noqa: E402

SCORES = np.arange(1, 11, dtype=np.float32)  # 1 to 10
LENGTHS = np.array([5, 3, 8, 8, 2, 9, 4, 8, 1, 7], dtype=np.int32)
CORPUS = np.array(["alpha"] * 6 + ["beta"] * 4, dtype=object)  # alpha holds the scores 1 to 6, beta 7 to 10


def test_number_and_label_statistics_against_hand_computed_numbers():
    score = report.number_statistics(SCORES)
    assert score["with_value"] == 10 and score["not_a_number"] == 0 and score["mean"] == 5.5
    # quantiles of 1..10 by linear interpolation: the value at position q * 9, counted from the first
    expected = {"0": 1.0, "0.01": 1.09, "0.05": 1.45, "0.1": 1.9, "0.25": 3.25, "0.5": 5.5, "0.75": 7.75, "0.9": 9.1, "0.95": 9.55, "0.99": 9.91, "1": 10.0}
    assert set(score["quantiles"]) == set(expected)
    for quantile, value in expected.items():
        assert abs(score["quantiles"][quantile] - value) < 1e-5, (quantile, score["quantiles"][quantile])
    # source lengths 5 3 8 8 2 9 4 8 1 7: sorted 1 2 3 4 5 7 8 8 8 9, median (5 + 7) / 2
    lengths = report.number_statistics(LENGTHS)
    assert lengths["quantiles"]["0.5"] == 6.0 and lengths["quantiles"]["0"] == 1 and lengths["quantiles"]["1"] == 9 and lengths["mean"] == 5.5
    # a value that is not a number is counted and left out of the rest
    with_gap = report.number_statistics(np.array([np.nan, 2.0, 4.0], dtype=np.float32))
    assert (with_gap["with_value"], with_gap["not_a_number"], with_gap["mean"]) == (3, 1, 3.0)
    assert "quantiles" not in report.number_statistics(np.array([np.nan], dtype=np.float32))

    sides = report.label_statistics(np.array(["source", "target", "source", "equal", "target", "source", "equal", "source", "target", "source"], dtype=object))
    assert sides["distinct_values"] == 3 and sides["counts"] == {"source": 5, "target": 3, "equal": 2}
    assert list(sides["counts"]) == ["source", "target", "equal"]  # most frequent first
    flags = report.label_statistics(np.array([False, True, False, False, True]))
    assert flags == {"with_value": 5, "distinct_values": 2, "counts": {"False": 3, "True": 2}} and list(flags["counts"]) == ["False", "True"]
    assert report.label_statistics(np.array([7, 3, 7], dtype=np.int32))["counts"] == {"7": 2, "3": 1}
    assert report.label_statistics(np.array(["b", "a", "b", None], dtype=object))["counts"] == {"b": 2, "None": 1, "a": 1}
    many = report.label_statistics(np.array([f"made-up-{index % 40}" for index in range(80)], dtype=object))
    assert len(many["counts"]) == report.LABELS_SHOWN + 1 and many["counts"][report.OTHER_VALUES] == 20 and many["distinct_values"] == 40


def test_quantiles_are_one_line_with_named_points():
    # The scores are 1 to 10: the median is 5.5 and the 90 % point 9.1 (position 0.9 * 9 from the first).
    headings, values = report.quantile_table(report.number_statistics(SCORES))
    assert headings == ["smallest", "1 %", "5 %", "10 %", "25 %", "median", "75 %", "90 %", "95 %", "99 %", "largest", "mean"]
    by_heading = dict(zip(headings, values))
    assert by_heading["smallest"] == 1.0 and by_heading["largest"] == 10.0 and by_heading["median"] == 5.5 and by_heading["mean"] == 5.5
    assert abs(by_heading["90 %"] - 9.1) < 1e-5 and abs(by_heading["1 %"] - 1.09) < 1e-5


def test_threshold_table_against_hand_computed_numbers():
    table = {entry["fraction"]: entry for entry in report.threshold_table(SCORES, CORPUS)}
    assert sorted(table) == [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
    # scores 1..10. A fraction f drops floor(10 f) rows from one end; the threshold is the last score kept.
    expected = {  # fraction: (at_least, kept, at_most, kept)
        0.01: (1, 10, 10, 10),  # 0 rows dropped
        0.05: (1, 10, 10, 10),
        0.1: (2, 9, 9, 9),
        0.25: (3, 8, 8, 8),  # 2 rows
        0.5: (6, 5, 5, 5),
        0.75: (8, 3, 3, 3),  # 7 rows
        0.9: (10, 1, 1, 1),
    }
    for fraction, (at_least, kept_bottom, at_most, kept_top) in expected.items():
        bottom, top = table[fraction]["drop_bottom_fraction"], table[fraction]["drop_top_fraction"]
        assert (bottom["at_least"], bottom["kept"], top["at_most"], top["kept"]) == (at_least, kept_bottom, at_most, kept_top), fraction
    assert table[0.5]["drop_bottom_fraction"]["kept_per_corpus"] == {"alpha": 1, "beta": 4}  # scores 6..10
    assert table[0.5]["drop_top_fraction"]["kept_per_corpus"] == {"alpha": 5}  # scores 1..5
    assert table[0.75]["drop_bottom_fraction"]["kept_per_corpus"] == {"beta": 3}
    assert table[0.1]["drop_top_fraction"]["kept_per_corpus"] == {"alpha": 6, "beta": 3}
    # The table uses the filter's own rule: for the lengths, dropping the top quarter (2 rows) resolves to "at most 8",
    # and the three rows of length 8 tie and stay, so 9 rows are kept.
    listed = {entry["fraction"]: entry for entry in report.threshold_table(LENGTHS, CORPUS)}[0.25]["drop_top_fraction"]
    assert filtering.resolve_relative("drop_top_fraction", 0.25, LENGTHS) == ("at_most", listed["at_most"]) and listed == {
        "at_most": 8, "kept": 9, "kept_per_corpus": {"alpha": 5, "beta": 4},
    }
    assert report.threshold_table(np.array([np.nan, np.nan]), np.array(["alpha", "alpha"], dtype=object)) == []


def test_rows_per_corpus_are_counted_by_number_as_by_name():
    names = np.array(["beta", "alpha", "beta", "gamma", "alpha"], dtype=object)
    index = report.CorpusIndex.of_names(names)
    assert index.names == ["beta", "alpha", "gamma"] and index.codes.tolist() == [0, 1, 0, 2, 1]  # in order of appearance
    assert index.counts() == {"beta": 2, "alpha": 2, "gamma": 1}
    first_and_last = np.array([True, False, False, False, True])
    assert index.counts(first_and_last) == {"beta": 1, "alpha": 1}  # a corpus without rows is left out
    assert index.select(first_and_last).counts() == {"beta": 1, "alpha": 1}
    assert index.select(~first_and_last).counts(np.array([False, True, True])) == {"beta": 1, "gamma": 1}
    assert report.corpus_counts(names) == index.counts() and report.corpus_counts(index, first_and_last) == {"beta": 1, "alpha": 1}
    assert report.CorpusIndex.of_names(np.array([], dtype=object)).counts() == {}

    # From a table, the file ids stand for the names. Rows of file 2 come before those of file 1 here,
    # as when the yaml lists its files in another order than their ids.
    table = store.Table(
        keys=np.arange(5), file_id=np.array([2, 2, 1, 1, 2], dtype=np.int32), line=np.arange(1, 6, dtype=np.int32),
        corpus=np.array(["beta", "beta", "alpha", "alpha", "beta"], dtype=object), columns={}, present={},
    )
    from_table = report.CorpusIndex.of_table(table)
    assert from_table.names == ["beta", "alpha"] and from_table.codes.tolist() == [0, 0, 1, 1, 0]
    assert from_table.counts() == report.corpus_counts(table.corpus) == {"beta": 3, "alpha": 2}
    pipeline = made_up_scored_pipeline()
    made_up = store.load_table(pipeline, ["quality.score"])
    assert report.CorpusIndex.of_table(made_up).counts() == {"alpha": 6, "beta": 4}
    # The threshold table gives the same answer for names and for an index.
    values = np.array([5.0, 1.0, 3.0, np.nan, 2.0], dtype=np.float32)
    assert report.threshold_table(values, names) == report.threshold_table(values, index)
    # 4 numbers: 1 2 3 5. Dropping the lowest quarter (1 row) keeps the rows of at least 2: beta 2 (5 and 3), alpha 1 (2).
    quarter = next(entry for entry in report.threshold_table(values, index) if entry["fraction"] == 0.25)
    assert quarter["drop_bottom_fraction"] == {"at_least": 2.0, "kept": 3, "kept_per_corpus": {"beta": 2, "alpha": 1}}

    # Counts of a flag, of a whole-number column and of a label column, most frequent first.
    flags = report.label_statistics(np.array([False, True, False, False, True]))
    assert flags == {"with_value": 5, "distinct_values": 2, "counts": {"False": 3, "True": 2}} and list(flags["counts"]) == ["False", "True"]
    assert report.label_statistics(np.array([7, 3, 7], dtype=np.int32))["counts"] == {"7": 2, "3": 1}
    assert report.label_statistics(np.array(["b", "a", "b", None], dtype=object))["counts"] == {"b": 2, "None": 1, "a": 1}


def test_charts_name_their_axes_and_write_numbers_out():
    assert report._plain_count(12_000_000) == "12,000,000" and report._plain_count(0) == "0"
    assert report._plain_count(0.25) == "0.25" and report._plain_count(1500.5) == "1,500.5"

    def tick_texts(axis):
        axis.figure.canvas.draw()
        return [label.get_text() for label in axis.get_ticklabels() if label.get_text()], axis.get_offset_text().get_text()

    counts = {"made-up-corpus-a": 12_403_136, "made-up-corpus-b": 1_625, "made-up-corpus-c": 0}
    figure = report.bar_figure(counts, "Rows per corpus", category_label="corpus")
    axes = figure.axes[0]
    assert axes.get_xlabel() == "number of rows" and axes.get_ylabel() == "corpus"
    ticks, offset = tick_texts(axes.xaxis)
    assert offset == "" and "10,000,000" in ticks and not any("e" in tick for tick in ticks)  # no '1e7' in a corner
    assert sorted(text.get_text() for text in axes.texts) == ["0", "1,625", "12,403,136"]  # each bar carries its number
    assert axes.get_xlim()[1] > 12_403_136  # with room for it after the longest bar
    stacked = report.bar_figure({"a": 3, "b": 1}, "kept and dropped", {"a": 2, "b": 0}, ("kept", "dropped"))
    assert sorted(text.get_text() for text in stacked.axes[0].texts) == ["1", "5"]  # the whole bar: kept plus dropped
    assert [text.get_text() for text in stacked.axes[0].get_legend().get_texts()] == ["kept", "dropped"]

    values = np.concatenate([np.full(3_000_000, 5, dtype=np.int32), np.arange(1, 2001, dtype=np.int32)])
    figure = report.histogram_figure(values, "made_up.length", value_label="length: characters in the made-up source")
    axes = figure.axes[0]
    assert axes.get_xlabel() == "length: characters in the made-up source" and axes.get_ylabel() == "number of rows"
    ticks, offset = tick_texts(axes.yaxis)
    assert offset == "" and "3,000,000" in ticks
    ticks, offset = tick_texts(axes.xaxis)
    assert offset == "" and "2,000" in ticks
    assert report.histogram_figure(values, "made_up.length").axes[0].get_xlabel() == "made_up.length"  # never without a name
    # The title counts the rows that lie outside the bars. The lengths 1 to 9 all have a bar; of the scores 1 to 10
    # the chart covers 1.009 to 9.991, so the two at the ends lie outside.
    assert "outside" not in report.histogram_figure(LENGTHS, "lengths").axes[0].get_title()
    assert report.rows_outside(LENGTHS, report.histogram_edges(LENGTHS)) == 0 and report.histogram_edges(LENGTHS).tolist() == [0.5 + n for n in range(10)]
    assert report.histogram_figure(SCORES, "scores").axes[0].get_title() == "scores  (2 rows outside the range shown)"
    # Whole numbers: every bar covers the same count of whole values. 630 values, each 100 times, is a flat
    # distribution, so all bars but the first and the last (which may be cut by the range shown) are equally tall.
    flat = np.repeat(np.arange(1, 631), 100).astype(np.int32)
    heights = [patch.get_height() for patch in report.histogram_figure(flat, "flat").axes[0].patches]
    assert len(set(heights[1:-1])) == 1 and len(heights) > 20, sorted(set(heights))


def test_a_table_and_a_chart_for_a_step_section():
    table = report.html_table(["name", "rows"], [["made-up <row> & more", 1234567], ["another", 0.25]])
    assert "<td class=\"text\">made-up &lt;row&gt; &amp; more</td><td>1,234,567</td>" in table and "<td>0.25</td>" in table
    out_dir = tempfile.mkdtemp(prefix="figures_")
    relative_path, image = report._save_figure(report.bar_figure({"made-up bar": 3}, "A made-up chart"), out_dir, "made up/chart")
    assert relative_path == os.path.join("figures", "made_up_chart.png") and os.path.getsize(os.path.join(out_dir, relative_path)) > 1000
    assert image.startswith('<img alt="made up/chart" src="data:image/png;base64,')  # the picture is inside the page
    assert report.parse_row_list_names(" a/b , subsets/c ") == ["a/b", "subsets/c"]


# ----------------------------------------------------------------------------------------------
# The report job: statistics.json and sections.json
# ----------------------------------------------------------------------------------------------


def test_the_report_job_writes_numbers_only():
    pipeline = made_up_scored_pipeline()
    folder = report.write_report(pipeline)
    assert folder == os.path.join(pipeline.work_folder, "report") and sorted(os.listdir(folder)) == ["sections.json", "statistics.json"]
    with open(os.path.join(folder, "statistics.json"), encoding="utf-8") as handle:
        written = handle.read()
    statistics = json.loads(written)
    assert not any(mark in written for mark in ("作り物", "编造"))  # in every made-up sentence: numbers only
    assert (statistics["pipeline"], statistics["input"], statistics["rows"]) == ("made_up", ["all"], {"input": 10})
    assert statistics["per_corpus"] == {"alpha": {"input": 6}, "beta": {"input": 4}}
    score = statistics["columns"]["quality.score"]
    assert (score["kind"], score["with_value"], score["not_a_number"], score["mean"], score["quantiles"]["0.5"]) == ("number", 10, 0, 5.5, 5.5)
    assert [entry["fraction"] for entry in score["thresholds"]] == [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9]
    assert statistics["columns"]["lengths.source_is_empty"] == {"kind": "flag", "with_value": 10, "distinct_values": 2, "counts": {"False": 8, "True": 2}}
    assert statistics["columns"]["quality.longer_side"]["counts"] == {"source": 5, "target": 3, "equal": 2}
    assert len(statistics["columns"]) == 8 and "additions" not in statistics
    with open(os.path.join(folder, "sections.json"), encoding="utf-8") as handle:
        assert json.load(handle) == {}  # no step of this pipeline adds anything

    assert report.main([pipeline.path]) == 0 and os.path.isfile(os.path.join(pipeline.work_folder, "pipeline.yaml"))
    assert report.main([pipeline.path, "--rows", "lengths/short"]) == 1  # that filter was not run: an error, not an empty report
    filtering.run_filter(pipeline, "lengths", "short")
    assert report.main([pipeline.path, "--rows", "lengths/short"]) == 0
    with open(os.path.join(folder, "statistics.json"), encoding="utf-8") as handle:
        on_the_row_list = json.load(handle)
    assert (on_the_row_list["rows"], on_the_row_list["input"], on_the_row_list["per_corpus"]) == ({"input": 5}, ["lengths/short"], {"alpha": {"input": 3}, "beta": {"input": 2}})
    assert not [name for name in os.listdir(folder) if ".tmp-" in name]
    # A pipeline without any value is refused.
    nothing = made_up_scored_pipeline(rows_with_quality=[])
    assert set(json.load(open(os.path.join(report.write_report(nothing), "statistics.json")))["columns"]) == {
        f"lengths.{name}" for name in ("score", "source_characters", "longer_side", "source_is_empty")}


def test_a_step_adds_its_own_sections():
    # A copy of the fake step that adds a section with a table and a chart.
    steps_dir = tempfile.mkdtemp(prefix="steps_")
    os.makedirs(os.path.join(steps_dir, "fake_score"))
    with open(os.path.join(DEFAULT_STEPS_DIR, "fake_score", "step.py"), encoding="utf-8") as handle:
        source = handle.read()
    source += '''

def _made_up_sections(self, context):
    from dataset_preprocessing.core import report

    table = report.html_table(["name", "rows"], [["made-up <row> of " + self.name, len(context.table)]])
    figure = report.bar_figure({"made-up bar": 3}, "A made-up chart")
    return [report.ReportSection("A made-up addition", table, {"made_up_count": len(context.table)}, {"made_up_chart_" + self.name: figure})]


FakeScoreStep.report_sections = _made_up_sections
'''
    with open(os.path.join(steps_dir, "fake_score", "step.py"), "w", encoding="utf-8") as handle:
        handle.write(source)
    pipeline = made_up_scored_pipeline()
    folder = report.write_report(pipeline, steps_dir=steps_dir)
    with open(os.path.join(folder, "sections.json"), encoding="utf-8") as handle:
        sections = json.load(handle)
    assert list(sections) == ["lengths", "quality"] and [section["title"] for section in sections["lengths"]] == ["A made-up addition"]
    assert "made-up &lt;row&gt; of lengths</td><td>10</td>" in sections["lengths"][0]["html"] and 'src="data:image/png;base64,' in sections["lengths"][0]["html"]
    assert "of quality</td>" in sections["quality"][0]["html"]
    assert sorted(os.listdir(os.path.join(folder, "figures"))) == ["made_up_chart_lengths.png", "made_up_chart_quality.png"]
    with open(os.path.join(folder, "statistics.json"), encoding="utf-8") as handle:
        assert json.load(handle)["additions"] == {"lengths": {"A made-up addition": {"made_up_count": 10}}, "quality": {"A made-up addition": {"made_up_count": 10}}}
    # A step's page shows what the step added, and only that step's.
    assert report_engine.StepPage(pipeline, "lengths", steps_dir=steps_dir).describe()["sections"] == sections["lengths"]
    assert report_engine.StepPage(pipeline, "quality", steps_dir=steps_dir).describe()["sections"] == sections["quality"]


if __name__ == "__main__":
    run_tests(globals())
