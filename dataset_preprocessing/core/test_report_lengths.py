"""Tests for core/report_lengths.py: the length statistics in the reports of the scoring steps
(features/17_dataset_preprocessing, todo K1).

Every row is made up: a source of n times one character, a target of m times another, and a score
written into the store by hand. Every expected number is worked out by hand in the comments.
Standalone script (also runs under pytest):
    python dataset_preprocessing/core/test_report_lengths.py
"""

import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import config, filtering, ingest, report, report_lengths, store  # noqa: E402
from dataset_preprocessing.core.step import load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import compute_step, run_tests, write_pipeline_yaml  # noqa: E402

# Twelve made-up rows in two datasets, in ingest order:
# (dataset, source characters, target characters, score, flag). A score of None: the scoring step has no
# value for the row. NaN: it has a value that is not a number. The length ratio is source ÷ target.
ROWS = [
    ("alpha", 4, 2, 0.9, False),     # row 1    ratio 2.0
    ("alpha", 8, 8, 0.8, False),     # row 2    ratio 1.0
    ("alpha", 10, 5, 0.7, True),     # row 3    ratio 2.0
    ("alpha", 12, 12, 0.6, False),   # row 4    ratio 1.0
    ("alpha", 20, 25, 0.5, False),   # row 5    ratio 0.8
    ("alpha", 30, 15, 0.2, True),    # row 6    ratio 2.0
    ("beta", 5, 10, 0.3, False),     # row 7    ratio 0.5
    ("beta", 15, 30, 0.4, False),    # row 8    ratio 0.5
    ("beta", 25, 20, 0.95, True),    # row 9    ratio 1.25
    ("beta", 40, 40, 0.1, False),    # row 10   ratio 1.0
    ("beta", 6, 3, None, False),     # row 11   no value in the scoring step
    ("beta", 7, 7, float("nan"), True),  # row 12   a score that is not a number
]
BANDS = [10, 20]  # the bands: up to 10, 11 to 20, over 20 characters
CPU = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}


def made_up_pipeline(filters=None, lengths_step=True, lengths_computed=True):
    """Ingest the twelve rows; compute their lengths with the real ``length_statistics`` step; store the made-up
    scores as the columns of a step ``quality`` (of type ``fake_score``, whose columns are a score and a flag)."""
    raw_dir = tempfile.mkdtemp(prefix="raw_")
    for dataset in ("alpha", "beta"):
        of_dataset = [row for row in ROWS if row[0] == dataset]
        for extension, character, side in (("jpn", "あ", 1), ("zho", "一", 2)):
            with open(os.path.join(raw_dir, f"{dataset}.{extension}"), "w", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(character * row[side] + "\n" for row in of_dataset))
    steps = [{"name": "quality", "type": "fake_score", "input": "all", "slurm": dict(CPU), "filters": filters or {}}]
    if lengths_step:
        steps.insert(0, {"name": "length_statistics", "type": "length_statistics", "input": "all", "slurm": dict(CPU)})
    raw = {
        "name": "made_up", "raw_dir": raw_dir, "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn", "target_language": "zho", "shard_size": 4,
        "report": {"sample_rows": 0, "length_bands": list(BANDS)},
        "single_job_slurm": dict(CPU),
        "files": [
            {"file_id": 1, "corpus": "alpha", "source": "alpha.jpn", "target": "alpha.zho"},
            {"file_id": 2, "corpus": "beta", "source": "beta.jpn", "target": "beta.zho"},
        ],
        "steps": steps,
    }
    pipeline = config.load_pipeline(write_pipeline_yaml(raw), sample=False)
    ingest.ingest(pipeline)
    if lengths_step and lengths_computed:
        compute_step(pipeline, "length_statistics")
    work_folder = store.WorkFolder(pipeline.work_folder)
    position = 0
    for shard in work_folder.shard_indices():
        keys = work_folder.read_shard_rows(shard)
        of_shard = ROWS[position:position + keys.size]
        position += keys.size
        scored = np.array([row[3] is not None for row in of_shard])
        columns = {
            "score": np.array([row[3] for row in of_shard if row[3] is not None], dtype=np.float32),
            "source_characters": np.array([row[1] for row in of_shard if row[3] is not None], dtype=np.int32),
            "longer_side": np.array(["equal" for row in of_shard if row[3] is not None], dtype=object),
            "source_is_empty": np.array([row[4] for row in of_shard if row[3] is not None], dtype=bool),  # the made-up flag
        }
        store.write_columns(work_folder, "quality", shard, keys[scored], columns, pipeline.step("quality").fingerprint, seconds=0.0)
    return pipeline


def context_of(pipeline):
    """What ``report.write_report`` hands the step ``quality``: every step's report columns for all rows."""
    steps = [load_step(step_config, pipeline) for step_config in pipeline.steps]
    table = store.load_table(pipeline, [name for step in steps for name in step.report_columns()])
    quality = next(step for step in steps if step.name == "quality")
    return report.ReportContext(pipeline, quality, table, store.WorkFolder(pipeline.work_folder).report_dir)


def close(found, expected):
    return found is not None and abs(found - expected) < 1e-6


# ----------------------------------------------------------------------------------------------
# The pieces
# ----------------------------------------------------------------------------------------------


def test_bands():
    assert report_lengths.band_labels([10, 20, 40]) == ["up to 10", "11 to 20", "21 to 40", "over 40"]
    assert report_lengths.band_labels([1000]) == ["up to 1,000", "over 1,000"]
    # An edge belongs to the band it ends: 10 is "up to 10", 11 is "11 to 20".
    assert report_lengths.band_of(np.array([0, 1, 10, 11, 20, 21, 40, 41, 1000]), [10, 20, 40]).tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3]


def test_band_statistics_against_hand_computed_values():
    values = np.array([0.9, 0.8, 0.7, 0.3, 0.6, 0.5, 0.4], dtype=np.float64)
    lengths = np.array([4, 8, 10, 5, 12, 20, 15])
    first, second, third = report_lengths.band_statistics(values, lengths, [10, 20])
    # Up to 10: 0.9 0.8 0.7 0.3. Sorted 0.3 0.7 0.8 0.9: the median is 0.75; the 10 % point lies 0.3 of the way from
    # 0.3 to 0.7 (0.42), the 90 % point 0.7 of the way from 0.8 to 0.9 (0.87).
    assert first["band"] == "up to 10" and first["rows"] == 4 and close(first["share"], 4 / 7)
    assert close(first["mean"], 0.675) and close(first["median"], 0.75) and close(first["low"], 0.42) and close(first["high"], 0.87)
    # 11 to 20: 0.6 0.5 0.4: median 0.5, 10 % 0.42, 90 % 0.58.
    assert second["rows"] == 3 and close(second["mean"], 0.5) and close(second["median"], 0.5) and close(second["low"], 0.42) and close(second["high"], 0.58)
    # A band without rows has no statistics.
    assert third == {"band": "over 20", "rows": 0, "share": 0.0, "mean": None, "low": None, "median": None, "high": None}


def test_spearman_against_hand_computed_values():
    assert report_lengths.average_ranks(np.array([10.0, 30.0, 20.0, 20.0])).tolist() == [0.0, 3.0, 1.5, 1.5]  # equal values share a rank
    assert close(report_lengths.spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])), 1.0)
    assert close(report_lengths.spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([4.0, 3.0, 2.0, 1.0])), -1.0)
    # Ranks 1 2 3 4 against 2 1 4 3: the differences are -1 1 -1 1, so 1 - 6 * 4 / (4 * 15) = 0.6.
    assert close(report_lengths.spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([20.0, 10.0, 40.0, 30.0])), 0.6)
    # With equal values: ranks 1 2.5 2.5 4 against 1 2 3.5 3.5. Around their mean of 2.5: -1.5 0 0 1.5 and
    # -1.5 -0.5 1 1; products 2.25 + 0 + 0 + 1.5 = 3.75; squares 4.5 and 4.5; 3.75 / 4.5.
    assert close(report_lengths.spearman(np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 3.0])), 3.75 / 4.5)
    assert report_lengths.spearman(np.array([1.0]), np.array([2.0])) is None  # one row
    assert report_lengths.spearman(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0])) is None  # a column of one value


def test_numbers_as_they_are_written():
    assert report_lengths.percent(0.5) == "50.0 %" and report_lengths.percent(1 / 3) == "33.3 %" and report_lengths.percent(None) == ""
    # Next to a point of a chart: three significant figures, written out, with thousands separators.
    assert [report_lengths.written_out(value) for value in (0.856, 0.5, 0.8561, 12.0, 0.0, -0.25)] == ["0.856", "0.5", "0.856", "12", "0", "-0.25"]
    assert [report_lengths.written_out(value) for value in (4500.0, 1234.56, 999.9, 123456.7)] == ["4,500", "1,230", "1,000", "123,000"]
    assert report_lengths.written_out(0.00012) == "0.00012"  # never 1.2e-04


# ----------------------------------------------------------------------------------------------
# The sections of a score
# ----------------------------------------------------------------------------------------------


def sections_by_title(sections):
    import matplotlib.pyplot as pyplot

    pyplot.close("all")  # the report job closes a chart when it saves it; here nothing saves them
    assert len({section.title for section in sections}) == len(sections)
    return {section.title: section for section in sections}


def test_score_by_length_band():
    pipeline = made_up_pipeline()
    sections = sections_by_title(report_lengths.score_by_length_sections(context_of(pipeline), "score"))
    assert list(sections) == [
        "quality.score by length", "Rank correlation (Spearman) of quality.score with length", "Thresholds on quality.score and the length of what they keep",
    ]
    statistics = sections["quality.score by length"].statistics
    assert statistics["rows"] == 10  # rows 11 and 12 have no score
    source = statistics["by_source_characters"]
    assert [band["band"] for band in source] == ["up to 10", "11 to 20", "over 20"]
    # By source length. Up to 10: rows 1 2 3 7 with 0.9 0.8 0.7 0.3 (as in the test above). 11 to 20: rows 4 5 8 with
    # 0.6 0.5 0.4. Over 20: rows 6 9 10 with 0.2 0.95 0.1: mean 1.25 / 3, median 0.2, 10 % 0.1 + 0.2 * 0.1 = 0.12,
    # 90 % 0.2 + 0.8 * 0.75 = 0.8.
    assert [band["rows"] for band in source] == [4, 3, 3] and [round(band["share"], 6) for band in source] == [0.4, 0.3, 0.3]
    assert close(source[0]["mean"], 0.675) and close(source[0]["median"], 0.75) and close(source[0]["low"], 0.42) and close(source[0]["high"], 0.87)
    assert close(source[1]["mean"], 0.5) and close(source[1]["median"], 0.5) and close(source[1]["low"], 0.42) and close(source[1]["high"], 0.58)
    assert close(source[2]["mean"], 1.25 / 3) and close(source[2]["median"], 0.2) and close(source[2]["low"], 0.12) and close(source[2]["high"], 0.8)
    # By target length. Up to 10: rows 1 2 3 7 again. 11 to 20: rows 4 6 9 with 0.6 0.2 0.95: mean 1.75 / 3, median
    # 0.6, 10 % 0.2 + 0.2 * 0.4 = 0.28, 90 % 0.6 + 0.8 * 0.35 = 0.88. Over 20: rows 5 8 10 with 0.5 0.4 0.1: mean 1 / 3,
    # median 0.4, 10 % 0.1 + 0.2 * 0.3 = 0.16, 90 % 0.4 + 0.8 * 0.1 = 0.48.
    target = statistics["by_target_characters"]
    assert [band["rows"] for band in target] == [4, 3, 3]
    assert close(target[0]["median"], 0.75)
    assert close(target[1]["mean"], 1.75 / 3) and close(target[1]["median"], 0.6) and close(target[1]["low"], 0.28) and close(target[1]["high"], 0.88)
    assert close(target[2]["mean"], 1 / 3) and close(target[2]["median"], 0.4) and close(target[2]["low"], 0.16) and close(target[2]["high"], 0.48)
    # The section holds a table and a chart per side; the tables name every point.
    section = sections["quality.score by length"]
    assert section.html.count("<table>") == 2 and list(section.figures) == ["quality.score_by_source_length", "quality.score_by_target_length"]
    for heading in ("source characters", "target characters", "rows", "share of rows", "mean", "10 %", "median", "90 %"):
        assert f">{heading}</th>" in section.html, heading
    assert "40.0 %" in section.html and "quantile" not in section.html


def test_the_chart_names_its_axes_and_carries_its_numbers():
    statistics = sections_by_title(report_lengths.score_by_length_sections(context_of(made_up_pipeline()), "score"))["quality.score by length"]
    figure = statistics.figures["quality.score_by_source_length"]
    axes = figure.axes[0]
    assert axes.get_xlabel() == "source length in characters" and axes.get_ylabel() == "quality.score"
    assert [label.get_text() for label in axes.get_xticklabels()] == ["up to 10", "11 to 20", "over 20"]
    assert "median" in axes.get_title() and "10 % to 90 %" in axes.get_title()
    assert [text.get_text() for text in axes.texts] == ["0.75", "0.5", "0.2"]  # the median of every band, written next to its point
    # A band without rows has no point and no number.
    empty_band = report_lengths.band_figure(
        report_lengths.band_statistics(np.array([0.5, 0.7]), np.array([5, 30]), [10, 20]), "made up", "length", "value"
    )
    assert [text.get_text() for text in empty_band.axes[0].texts] == ["0.5", "0.7"] and len(empty_band.axes[0].get_xticklabels()) == 3


def test_rank_correlation_over_all_rows_and_per_dataset():
    found = sections_by_title(report_lengths.score_by_length_sections(context_of(made_up_pipeline()), "score"))[
        "Rank correlation (Spearman) of quality.score with length"
    ].statistics
    assert list(found) == ["all datasets", "alpha", "beta"]
    # All ten rows. Ranks of the source length (rows 1 to 10): 1 3 4 5 7 9 2 6 8 10; of the score: 9 8 7 6 5 2 3 4 10 1.
    # Differences -8 -5 -3 -1 2 7 -1 2 -2 9, squares 64 25 9 1 4 49 1 4 4 81 = 242: 1 - 6 * 242 / 990.
    everything = found["all datasets"]
    assert everything["rows"] == 10 and close(everything["source_characters"], 1 - 6 * 242 / 990)
    # Ranks of the target length: 1 3 2 5 8 6 4 9 7 10. Differences -8 -5 -5 -1 3 4 1 5 -3 9, squares 256: 1 - 6 * 256 / 990.
    assert close(everything["target_characters"], 1 - 6 * 256 / 990)
    # The ratio has equal values: 2 1 2 1 0.8 2 0.5 0.5 1.25 1, ranks 9 5 9 5 3 9 1.5 1.5 7 5. Around the mean 5.5 the
    # products with the score's ranks sum to 30; the squares to 78 and 82.5.
    assert close(everything["length_ratio"], 30 / math.sqrt(78 * 82.5))
    # alpha (rows 1 to 6): the score falls as the source grows: -1. Target ranks 1 3 2 4 6 5 against 6 5 4 3 2 1:
    # squares 25 4 4 1 16 16 = 66: 1 - 6 * 66 / 210. Ratio ranks 5 2.5 5 2.5 1 5: products 3.5, squares 15 and 17.5.
    alpha = found["alpha"]
    assert alpha["rows"] == 6 and close(alpha["source_characters"], -1.0) and close(alpha["target_characters"], 1 - 6 * 66 / 210)
    assert close(alpha["length_ratio"], 3.5 / math.sqrt(15 * 17.5))
    # beta (rows 7 to 10): source ranks 1 2 3 4 against 2 3 4 1: squares 12: 1 - 72 / 60 = -0.2. Target ranks 1 3 2 4:
    # squares 14: 1 - 84 / 60 = -0.4. Ratio ranks 1.5 1.5 4 3: products 1.5, squares 4.5 and 5.
    beta = found["beta"]
    assert beta["rows"] == 4 and close(beta["source_characters"], -0.2) and close(beta["target_characters"], -0.4)
    assert close(beta["length_ratio"], 1.5 / math.sqrt(4.5 * 5))


def test_thresholds_with_the_length_of_what_they_keep():
    found = sections_by_title(report_lengths.score_by_length_sections(context_of(made_up_pipeline()), "score"))[
        "Thresholds on quality.score and the length of what they keep"
    ]
    thresholds = {entry["fraction"]: entry for entry in found.statistics["thresholds"]}
    assert list(thresholds) == list(report.THRESHOLD_FRACTIONS) and found.statistics["rows"] == 10
    # The scores sorted: 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 (rows 10 6 7 8 5 4 3 2 1 9).
    # 1 % of 10 rows is no row: everything is kept. Source lengths sorted 4 5 8 10 12 15 20 25 30 40: median 13.5;
    # target lengths sorted 2 5 8 10 12 15 20 25 30 40: median 13.5.
    lowest = thresholds[0.01]["drop_bottom_fraction"]
    assert close(lowest["threshold"], 0.1) and lowest["kept"] == 10 and lowest["source_median"] == 13.5 and lowest["target_median"] == 13.5
    # 10 %: row 10 goes; at least 0.2. Source lengths of the 9 kept: 4 5 8 10 12 15 20 25 30: median 12; target 2 5 8 10 12 15 20 25 30: 12.
    tenth = thresholds[0.1]["drop_bottom_fraction"]
    assert close(tenth["threshold"], 0.2) and tenth["kept"] == 9 and tenth["source_median"] == 12 and tenth["target_median"] == 12
    # 50 %: at least 0.6 keeps rows 4 3 2 1 9: source 12 10 8 4 25 (median 10), target 12 5 8 2 20 (median 8).
    half = thresholds[0.5]["drop_bottom_fraction"]
    assert close(half["threshold"], 0.6) and half["kept"] == 5 and half["source_median"] == 10 and half["target_median"] == 8
    # 90 %: only row 9 is kept.
    most = thresholds[0.9]["drop_bottom_fraction"]
    assert close(most["threshold"], 0.95) and most["kept"] == 1 and most["source_median"] == 25 and most["target_median"] == 20
    # Dropping the highest 50 %: at most 0.5 keeps rows 10 6 7 8 5: source 40 30 5 15 20 (median 20), target 40 15 10 30 25 (median 25).
    top_half = thresholds[0.5]["drop_top_fraction"]
    assert close(top_half["threshold"], 0.5) and top_half["kept"] == 5 and top_half["source_median"] == 20 and top_half["target_median"] == 25
    # The thresholds are the pipeline's filter's own: a filter that drops the lowest half resolves to the same value.
    with_filter = made_up_pipeline({"upper_half": {"input": "all", "keep": [{"column": "score", "drop_bottom_fraction": 0.5}], "missing": "drop"}})
    filtering.run_filter(with_filter, "quality", "upper_half")
    record = filtering.read_filter_record(store.WorkFolder(with_filter.work_folder), "quality", "upper_half")
    assert close(record["resolved"][0]["resolved"]["value"], half["threshold"]) and record["counts"]["kept"] == half["kept"]
    assert found.html.count("<table>") == 2 and "share dropped" in found.html and "quality.score at least" in found.html and "quality.score at most" in found.html


def test_what_a_filter_does_to_length():
    filters = {
        # Scores up to 0.9: row 9 (0.95) goes, and so do rows 11 and 12, which have no score. Nine rows are left.
        "not_the_best": {"input": "all", "keep": [{"column": "score", "at_most": 0.9}], "missing": "drop"},
        # Of those nine, the scores of at least 0.5: rows 1 2 3 4 5.
        "good": {"input": "quality/not_the_best", "keep": [{"column": "score", "at_least": 0.5}]},
        "never_run": {"input": "all", "keep": [{"column": "score", "at_least": 0.9}]},
    }
    pipeline = made_up_pipeline(filters)
    assert filtering.run_filter(pipeline, "quality", "not_the_best").rows_kept == 9
    assert filtering.run_filter(pipeline, "quality", "good").rows_kept == 5
    sections = sections_by_title(report_lengths.score_by_length_sections(context_of(pipeline), "score"))
    title = "Lengths of what the filter quality/good keeps"
    assert title in sections and "Lengths of what the filter quality/not_the_best keeps" in sections
    assert not any("never_run" in name for name in sections)  # only filters that have been run
    statistics = sections[title].statistics
    # The filter's input is rows 1 to 8 and 10, not all rows. By source length: up to 10 are rows 1 2 3 7, of which
    # 1 2 3 are kept; 11 to 20 are rows 4 5 8, kept 4 5; over 20 are rows 6 10, none kept.
    source = statistics["by_source_characters"]
    assert [(band["rows_in"], band["rows_kept"]) for band in source] == [(4, 3), (3, 2), (2, 0)]
    assert close(source[0]["share_kept"], 0.75) and close(source[1]["share_kept"], 2 / 3) and source[2]["share_kept"] == 0.0
    # By target length: up to 10 are rows 1 2 3 7 (kept 1 2 3); 11 to 20 rows 4 6 (kept 4); over 20 rows 5 8 10 (kept 5).
    assert [(band["rows_in"], band["rows_kept"]) for band in statistics["by_target_characters"]] == [(4, 3), (2, 1), (3, 1)]
    lengths = statistics["lengths"]
    # Input (rows 1 to 8 and 10): source lengths sorted 4 5 8 10 12 15 20 30 40: median 12, 90 % 30 + 0.2 * 10 = 32;
    # target sorted 2 5 8 10 12 15 25 30 40: median 12, 90 % 32.
    assert lengths["input"] == {"rows": 9, "source_median": 12.0, "source_high": 32.0, "target_median": 12.0, "target_high": 32.0}
    # Kept (rows 1 2 3 4 5): source 4 8 10 12 20: median 10, 90 % 12 + 0.6 * 8 = 16.8; target 2 5 8 12 25: median 8,
    # 90 % 12 + 0.6 * 13 = 19.8.
    kept = lengths["kept"]
    assert kept["rows"] == 5 and kept["source_median"] == 10.0 and close(kept["source_high"], 16.8) and kept["target_median"] == 8.0 and close(kept["target_high"], 19.8)
    # Dropped (rows 6 7 8 10): source 5 15 30 40: median 22.5, 90 % 30 + 0.7 * 10 = 37; target 10 15 30 40: the same.
    assert lengths["dropped"] == {"rows": 4, "source_median": 22.5, "source_high": 37.0, "target_median": 22.5, "target_high": 37.0}
    assert sections[title].html.count("<table>") == 3 and "share kept" in sections[title].html and "75.0 %" in sections[title].html
    # A band of the first filter without any row kept still has its line: 0 of the 3 rows over 20 ... rows 6 9 10: 6 and 10 are kept.
    first = sections["Lengths of what the filter quality/not_the_best keeps"].statistics
    assert [(band["rows_in"], band["rows_kept"]) for band in first["by_source_characters"]] == [(6, 4), (3, 3), (3, 2)]


def test_the_sections_are_left_out_with_a_note_when_there_are_no_lengths():
    # The step is in the pipeline but has not been run on the rows.
    (section,) = report_lengths.score_by_length_sections(context_of(made_up_pipeline(lengths_computed=False)), "score")
    assert section.title == "quality.score by length" and section.statistics["shown"] is False
    assert "length_statistics has no lengths for these rows" in section.html and "<table>" not in section.html
    # The pipeline has no such step.
    (section,) = report_lengths.score_by_length_sections(context_of(made_up_pipeline(lengths_step=False)), "score")
    assert section.statistics["shown"] is False and "no step of type length_statistics" in section.html
    # A step without any score adds nothing.
    pipeline = made_up_pipeline()
    context = context_of(pipeline)
    context.table.present["quality.score"][:] = False
    assert report_lengths.score_by_length_sections(context, "score") == []


# ----------------------------------------------------------------------------------------------
# The sections of a flag
# ----------------------------------------------------------------------------------------------


def test_flag_in_all_per_dataset_and_per_length_band():
    sections = report_lengths.flag_by_length_sections(context_of(made_up_pipeline()), "source_is_empty", "Made-up flag", "flagged")
    (section,) = sections
    statistics = section.statistics
    # Eleven rows have a value (not row 11). The flag is true for rows 3 6 (alpha) and 9 12 (beta).
    assert statistics["per_dataset"] == {
        "all datasets": {"rows": 11, "true": 4, "share": 4 / 11},
        "alpha": {"rows": 6, "true": 2, "share": 2 / 6},
        "beta": {"rows": 5, "true": 2, "share": 2 / 5},
    }
    # By source length: up to 10 are rows 1 2 3 7 12 (true: 3 12); 11 to 20 rows 4 5 8 (none); over 20 rows 6 9 10 (true: 6 9).
    assert [(band["rows"], band["true"]) for band in statistics["by_source_characters"]] == [(5, 2), (3, 0), (3, 2)]
    # By target length: up to 10 are rows 1 2 3 7 12 (true: 3 12); 11 to 20 rows 4 6 9 (true: 6 9); over 20 rows 5 8 10 (none).
    assert [(band["rows"], band["true"]) for band in statistics["by_target_characters"]] == [(5, 2), (3, 2), (3, 0)]
    assert close(statistics["by_source_characters"][0]["share"], 0.4)
    assert section.title == "Made-up flag" and section.html.count("<table>") == 3
    assert ">flagged</th>" in section.html and "36.4 %" in section.html  # 4 of 11

    # Without lengths: the counts per dataset, and a note in place of the bands.
    first, second = report_lengths.flag_by_length_sections(context_of(made_up_pipeline(lengths_computed=False)), "source_is_empty", "Made-up flag", "flagged")
    assert first.statistics["per_dataset"]["all datasets"] == {"rows": 11, "true": 4, "share": 4 / 11} and first.html.count("<table>") == 1
    assert second.title == "Made-up flag, by length" and second.statistics["shown"] is False


if __name__ == "__main__":
    run_tests(globals())
