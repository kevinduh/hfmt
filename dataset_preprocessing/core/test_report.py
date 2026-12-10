"""Tests for core/report.py (features/17_dataset_preprocessing, todo D3).

Ten made-up rows with known values (``testing_support.MADE_UP_VALUES``): scores 1 to 10 in ingest
order, six rows in corpus ``alpha`` and four in ``beta``. Run standalone inside the CPU environment
(it also runs under pytest):
    python dataset_preprocessing/core/test_report.py
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, report, store  # noqa: E402
from dataset_preprocessing.core.report import ReportSection  # noqa: E402
from dataset_preprocessing.core.step import load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    made_up_scored_pipeline,
    made_up_source,
    made_up_target,
    run_tests,
)

SCORE_AT_LEAST_4 = {"at_least_4": {"input": "all", "keep": [{"column": "score", "at_least": 4}]}}
TEXT_MARKS = ("作り物", "编造", "alpha</b>", "&lt;b&gt;")  # pieces of the made-up sentences, raw and escaped


def filtered_report(filters=SCORE_AT_LEAST_4, name="at_least_4", **setup):
    """Run a filter of the made-up pipeline with its report; return (pipeline, report folder, statistics)."""
    pipeline = made_up_scored_pipeline(filters, **setup)
    filtering.run_filter(pipeline, "quality", name)
    out_dir = store.WorkFolder(pipeline.work_folder).filter_report_dir("quality", name)
    with open(os.path.join(out_dir, "statistics.json"), encoding="utf-8") as handle:
        return pipeline, out_dir, json.load(handle)


def read(out_dir, name):
    with open(os.path.join(out_dir, name), encoding="utf-8") as handle:
        return handle.read()


def samples(out_dir):
    with open(os.path.join(out_dir, "samples.tsv"), encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_statistics_against_hand_computed_numbers():
    _, _, statistics = filtered_report()
    assert statistics["step"] == "quality" and statistics["filter"] == "at_least_4" and statistics["pipeline"] == "made_up"
    # scores 1..10, kept at 4 or more: 7 kept, 3 dropped
    assert statistics["rows"] == {"input": 10, "without_value": 0, "kept": 7, "dropped": 3, "with_value": 10}
    # alpha has the scores 1..6 (3 kept), beta 7..10 (all kept)
    assert statistics["per_corpus"] == {
        "alpha": {"input": 6, "with_value": 6, "kept": 3, "dropped": 3},
        "beta": {"input": 4, "with_value": 4, "kept": 4, "dropped": 0},
    }
    assert statistics["conditions"] == [{"column": "quality.score", "operator": "at_least", "value": 4, "rows_passing": 7}]

    score = statistics["columns"]["quality.score"]
    assert score["kind"] == "number" and score["with_value"] == 10 and score["not_a_number"] == 0 and score["mean"] == 5.5
    # quantiles of 1..10 by linear interpolation: the value at position q * 9, counted from the first
    expected = {"0": 1.0, "0.01": 1.09, "0.05": 1.45, "0.1": 1.9, "0.25": 3.25, "0.5": 5.5, "0.75": 7.75, "0.9": 9.1, "0.95": 9.55, "0.99": 9.91, "1": 10.0}
    assert set(score["quantiles"]) == set(expected)
    for quantile, value in expected.items():
        assert abs(score["quantiles"][quantile] - value) < 1e-5, (quantile, score["quantiles"][quantile])

    # source lengths 5 3 8 8 2 9 4 8 1 7: sorted 1 2 3 4 5 7 8 8 8 9, median (5 + 7) / 2
    lengths = statistics["columns"]["quality.source_characters"]
    assert lengths["quantiles"]["0.5"] == 6.0 and lengths["quantiles"]["0"] == 1 and lengths["quantiles"]["1"] == 9
    assert lengths["mean"] == 5.5

    sides = statistics["columns"]["quality.longer_side"]
    assert sides["kind"] == "label" and sides["distinct_values"] == 3
    assert sides["counts"] == {"source": 5, "target": 3, "equal": 2} and list(sides["counts"]) == ["source", "target", "equal"]
    empty = statistics["columns"]["quality.source_is_empty"]
    assert empty["kind"] == "flag" and empty["counts"] == {"False": 8, "True": 2}


def test_threshold_table_against_hand_computed_numbers():
    _, _, statistics = filtered_report()
    table = {entry["fraction"]: entry for entry in statistics["columns"]["quality.score"]["thresholds"]}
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
    # per corpus: alpha holds the scores 1..6 and beta 7..10
    assert table[0.5]["drop_bottom_fraction"]["kept_per_corpus"] == {"alpha": 1, "beta": 4}  # scores 6..10
    assert table[0.5]["drop_top_fraction"]["kept_per_corpus"] == {"alpha": 5}  # scores 1..5
    assert table[0.75]["drop_bottom_fraction"]["kept_per_corpus"] == {"beta": 3}
    assert table[0.1]["drop_top_fraction"]["kept_per_corpus"] == {"alpha": 6, "beta": 3}

    # the table uses the filter's own rule: the threshold it lists for a fraction is the one the filter resolves to
    half = {"half": {"input": "all", "keep": [{"column": "source_characters", "drop_top_fraction": 0.25}]}}
    _, _, statistics = filtered_report(half, "half")
    listed = {entry["fraction"]: entry for entry in statistics["columns"]["quality.source_characters"]["thresholds"]}[0.25]
    resolved = statistics["conditions"][0]
    assert resolved["resolved"] == {"operator": "at_most", "value": listed["drop_top_fraction"]["at_most"]} and resolved["resolved"]["value"] == 8
    assert listed["drop_top_fraction"]["kept"] == statistics["rows"]["kept"] == 9  # the three rows of length 8 tie and stay
    assert report.threshold_table(np.array([np.nan, np.nan]), np.array(["alpha", "alpha"], dtype=object)) == []


def test_sample_rows_are_the_rows_nearest_the_threshold():
    pipeline, out_dir, _ = filtered_report(sample_rows=2)
    rows = samples(out_dir)
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    assert list(groups) == [
        "random kept rows",
        "random dropped rows",
        "nearest to the threshold, passing: quality.score at least 4",
        "nearest to the threshold, failing: quality.score at least 4",
    ]
    assert all(len(group) == 2 for group in groups.values())
    scores = lambda name: [float(row["score"]) for row in groups[name]]  # noqa: E731
    # just above the threshold: 4 and 5. Just below: 3 and 2. That is where the threshold is judged.
    assert scores("nearest to the threshold, passing: quality.score at least 4") == [4.0, 5.0]
    assert scores("nearest to the threshold, failing: quality.score at least 4") == [3.0, 2.0]
    assert all(score >= 4 for score in scores("random kept rows")) and all(score < 4 for score in scores("random dropped rows"))

    # every sample row carries its row id, its corpus, the step's values and both sides of its text
    for row in rows:
        file_id, line = int(row["file_id"]), int(row["line"])
        assert row["source"] == made_up_source(file_id, line) and row["target"] == made_up_target(file_id, line)
        assert row["corpus"] == {1: "alpha", 2: "beta"}[file_id]
        assert set(row) == {"group", "file_id", "line", "corpus", "score", "source_characters", "longer_side", "source_is_empty", "source", "target"}
    first_failing = groups["nearest to the threshold, failing: quality.score at least 4"][0]
    assert (first_failing["file_id"], first_failing["line"], first_failing["longer_side"]) == ("1", "3", "source")

    # the page shows the same rows, with the text escaped (the made-up source holds '<b>' and the target '&')
    page = read(out_dir, "report.html")
    assert "作り物の文 &lt;b&gt;alpha&lt;/b&gt; 3 です" in page and "<b>alpha</b>" not in page
    assert "编造的句子 &amp; alpha 3" in page
    assert "nearest to the threshold, passing" in page

    # an at_most threshold, and a relative one: the nearest rows are on the right sides
    at_most = {"low": {"input": "all", "keep": [{"column": "score", "drop_top_fraction": 0.3}]}}  # at most 7
    _, out_dir, _ = filtered_report(at_most, "low", sample_rows=2)
    groups = {}
    for row in samples(out_dir):
        groups.setdefault(row["group"], []).append(float(row["score"]))
    assert groups["nearest to the threshold, passing: quality.score at most 7"] == [7.0, 6.0]
    assert groups["nearest to the threshold, failing: quality.score at most 7"] == [8.0, 9.0]

    # the report's text lookup returns the text of exactly the rows asked for
    step = load_step(pipeline.step("quality"), pipeline)
    table = store.load_table(pipeline, step.report_columns())
    context = report.ReportContext(pipeline, step, table, None, None, None, out_dir)
    texts = context.text_of(table.keys[[0, 9]])
    assert texts == {int(table.keys[0]): (made_up_source(1, 1), made_up_target(1, 1)), int(table.keys[9]): (made_up_source(2, 4), made_up_target(2, 4))}


def test_every_chart_is_written_and_embedded():
    _, out_dir, statistics = filtered_report()
    figures = sorted(os.listdir(os.path.join(out_dir, "figures")))
    # one chart per column, and the rows per corpus
    assert figures == [
        "quality.longer_side.png", "quality.score.png", "quality.source_characters.png", "quality.source_is_empty.png", "rows_per_corpus.png",
    ]
    for name in figures:
        with open(os.path.join(out_dir, "figures", name), "rb") as handle:
            content = handle.read()
        assert content[:8] == b"\x89PNG\r\n\x1a\n" and len(content) > 2000, name  # a real image, not an empty file
    page = read(out_dir, "report.html")
    assert page.count('src="data:image/png;base64,') == len(figures)  # every chart is in the page itself
    assert page.startswith("<!doctype html>") and "<h1>quality / at_least_4</h1>" in page
    assert sorted(os.listdir(out_dir)) == ["figures", "report.html", "samples.tsv", "statistics.json"]
    # the page states the filter and its numbers
    for expected in ("at least 4", "<h2>Rows per corpus</h2>", "<h2>quality.score</h2>", "What a relative filter would keep", "70.0 %"):
        assert expected in page, expected


def test_sample_rows_off_leaves_no_text_in_any_file():
    pipeline, out_dir, _ = filtered_report(sample_rows=0)
    assert sorted(os.listdir(out_dir)) == ["figures", "report.html", "statistics.json"]  # no samples.tsv
    for name in ("report.html", "statistics.json"):
        content = read(out_dir, name)
        for mark in TEXT_MARKS:
            assert mark not in content, (name, mark)
    assert "Sample rows" not in read(out_dir, "report.html")

    # with sample rows on, the text is in samples.tsv and the page, and still never in statistics.json
    _, with_samples, _ = filtered_report(sample_rows=3)
    assert "作り物" in read(with_samples, "samples.tsv") and "作り物" in read(with_samples, "report.html")
    for mark in TEXT_MARKS:
        assert mark not in read(with_samples, "statistics.json"), mark

    # a samples.tsv left by an earlier run is removed when sample rows are turned off
    stale = os.path.join(out_dir, "samples.tsv")
    with open(stale, "w", encoding="utf-8") as handle:
        handle.write("group\tsource\nold\t作り物\n")
    filtering.run_filter(pipeline, "quality", "at_least_4")
    assert not os.path.exists(stale)


def test_report_without_a_filter():
    pipeline = made_up_scored_pipeline(sample_rows=4)
    out_dir = report.run_report(pipeline, "quality")
    assert out_dir == store.WorkFolder(pipeline.work_folder).report_dir("quality")
    statistics = json.loads(read(out_dir, "statistics.json"))
    assert statistics["filter"] is None and statistics["rows"] == {"input": 10, "with_value": 10} and "conditions" not in statistics
    assert statistics["per_corpus"] == {"alpha": {"input": 6, "with_value": 6}, "beta": {"input": 4, "with_value": 4}}
    rows = samples(out_dir)
    assert len(rows) == 4 and {row["group"] for row in rows} == {"random rows"}
    assert "<h1>quality</h1>" in read(out_dir, "report.html")

    # the same rows are sampled on every run
    report.run_report(pipeline, "quality")
    assert samples(out_dir) == rows
    # on a named row list
    filtering.run_filter(pipeline, "lengths", "short", write_report=False)
    report.run_report(pipeline, "quality", rows="lengths/short")
    assert json.loads(read(out_dir, "statistics.json"))["rows"] == {"input": 5, "with_value": 5}


def test_rows_without_a_value_are_counted():
    scored = [(1, 1), (1, 2), (1, 3), (2, 1)]  # 'quality' was run on four of the ten rows
    pipeline = made_up_scored_pipeline(rows_with_quality=scored, sample_rows=0)
    statistics = json.loads(read(report.run_report(pipeline, "quality"), "statistics.json"))
    assert statistics["rows"] == {"input": 10, "with_value": 4}
    assert statistics["per_corpus"] == {"alpha": {"input": 6, "with_value": 3}, "beta": {"input": 4, "with_value": 1}}
    assert statistics["columns"]["quality.score"]["with_value"] == 4 and statistics["columns"]["quality.score"]["mean"] == 3.25
    # a filter that drops them says how many
    filters = {"any": {"input": "all", "keep": [{"column": "score", "at_least": 0}], "missing": "drop"}}
    _, _, statistics = filtered_report(filters, "any", rows_with_quality=scored, sample_rows=0)
    assert statistics["rows"] == {"input": 10, "without_value": 6, "kept": 4, "dropped": 6, "with_value": 4}


def test_a_step_can_add_its_own_sections():
    pipeline = made_up_scored_pipeline(SCORE_AT_LEAST_4, sample_rows=0)
    step = load_step(pipeline.step("quality"), pipeline)
    table = store.load_table(pipeline, step.report_columns())
    outcome = step.filter(table, pipeline.filter("quality", "at_least_4"))
    seen = {}

    def sections(context):
        seen["rows"], seen["kept"] = len(context.table), int(context.kept.sum())
        figure = report.bar_figure({"made-up bar": 3}, "A made-up chart")
        table_html = report.html_table(["name", "rows"], [["made-up <row>", 1234567]])
        return [ReportSection("A made-up addition", table_html, {"made_up_count": 3}, {"made_up_chart": figure})]

    step.report_sections = sections
    out_dir = os.path.join(pipeline.work_folder, "report_with_addition")
    statistics = report.write_report(pipeline, step, table, out_dir, pipeline.filter("quality", "at_least_4"), outcome)
    assert seen == {"rows": 10, "kept": 7}
    assert statistics["additions"] == {"A made-up addition": {"made_up_count": 3}}
    page = read(out_dir, "report.html")
    assert "<h2>A made-up addition</h2>" in page and "made-up &lt;row&gt;" in page and "1,234,567" in page
    assert os.path.isfile(os.path.join(out_dir, "figures", "made_up_chart.png"))
    assert page.count('src="data:image/png;base64,') == 6


if __name__ == "__main__":
    run_tests(globals())
