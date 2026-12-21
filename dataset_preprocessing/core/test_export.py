"""Tests for core/export.py, and for the export in the runner (the launch and ``status``).

The ten made-up rows of ``testing_support`` (scores 1 to 10, in ingest order):

    row                 1  2  3  4  5  6  7  8  9  10
    shard               0  0  0  0  1  1  1  1  2  2
    corpus              alpha (file 1, lines 1 to 6)   beta (file 2, lines 1 to 4, rows 7 to 10)
    score               1  2  3  4  5  6  7  8  9  10
    source_characters   5  3  8  8  2  9  4  8  1  7

``lengths/short`` keeps a source of at most 5 characters (rows 1 2 5 7 9); ``quality/high`` a score
of at least 6 (rows 6 to 10); ``quality/high_and_short`` reads ``lengths/short`` and keeps a score
of at least 6 (rows 7 and 9). Every expected line and count is worked out by hand from this table.
Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_export.py
"""

import hashlib
import os
import subprocess
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import atomic, export, filtering, rows, runner  # noqa: E402
from dataset_preprocessing.core.config import ConfigError  # noqa: E402
from dataset_preprocessing.core.export import ExportError  # noqa: E402
from dataset_preprocessing.core.runner import Flags, RunnerError  # noqa: E402
from dataset_preprocessing.core.store import WorkFolder  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MADE_UP_ROWS,
    expect_error,
    made_up_pipeline_from_pairs,
    made_up_scored_pipeline,
    made_up_source,
    made_up_target,
    reload_with,
    run_tests,
    step_entry,
)

LAUNCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch.sh")
FILTERS = {
    "high": {"input": "all", "keep": [{"column": "score", "at_least": 6}]},
    "high_and_short": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 6}]},
}


def text_of(row_numbers, make):
    """One side of the made-up rows with these numbers (1 to 10), as the bytes of a file with one row per line."""
    return "".join(make(*MADE_UP_ROWS[number - 1]) + "\n" for number in row_numbers).encode("utf-8")


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def read_record(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def with_filter(pipeline, step_name, filter_name, **settings):
    """The pipeline again, with other settings in one filter (same work folder)."""
    return reload_with(pipeline, lambda raw: step_entry(raw, step_name)["filters"][filter_name].update(settings))


def test_the_files_hold_the_text_of_the_rows_in_ingest_order():
    pipeline = made_up_scored_pipeline(FILTERS)
    work_folder = WorkFolder(pipeline.work_folder)
    filtering.run_filter(pipeline, "quality", "high")
    summary = export.run_export(pipeline, "quality/high")
    folder = os.path.join(pipeline.work_folder, "exports", "quality.high")
    assert (summary.row_list, summary.rows) == ("quality/high", 5)
    assert summary.source_path == os.path.join(folder, "quality.high.jpn") and summary.target_path == os.path.join(folder, "quality.high.zho")
    # Rows 6 to 10: the last row of alpha, then the four of beta. Shard 0 holds none of them.
    source, target = read_bytes(summary.source_path), read_bytes(summary.target_path)
    assert source == text_of([6, 7, 8, 9, 10], made_up_source) and target == text_of([6, 7, 8, 9, 10], made_up_target)
    assert source.count(b"\n") == target.count(b"\n") == 5
    # The record: the row list as the filter wrote it, the rows per corpus, and the checksums of the two files.
    record = read_record(summary.record_path)
    with open(work_folder.filter_yaml("quality", "high"), encoding="utf-8") as handle:
        assert record["row_list_digest"] == yaml.safe_load(handle)["kept_digest"]
    assert (record["row_list"], record["rows"]) == ("quality/high", 5) and record["git_rev"] and record["created_at"]
    assert record["files"] == {
        "source": {"name": "quality.high.jpn", "sha256": hashlib.sha256(source).hexdigest()},
        "target": {"name": "quality.high.zho", "sha256": hashlib.sha256(target).hexdigest()},
    }
    assert record["rows_per_corpus"] == [{"file_id": 1, "corpus": "alpha", "rows": 1}, {"file_id": 2, "corpus": "beta", "rows": 4}]
    assert sorted(os.listdir(folder)) == ["export.yaml", "quality.high.jpn", "quality.high.zho"]  # and no temporary file

    # A second export gives the same files.
    again = read_record(export.run_export(pipeline, "quality/high").record_path)
    assert again["files"] == record["files"] and read_bytes(summary.source_path) == source and read_bytes(summary.target_path) == target

    # A filter that reads another filter: rows 7 and 9, one in shard 1 and one in shard 2.
    filtering.run_filter(pipeline, "lengths", "short")
    filtering.run_filter(pipeline, "quality", "high_and_short")
    chained = export.run_export(pipeline, "quality/high_and_short")
    assert read_bytes(chained.source_path) == text_of([7, 9], made_up_source) and read_bytes(chained.target_path) == text_of([7, 9], made_up_target)
    assert read_record(chained.record_path)["rows_per_corpus"] == [{"file_id": 2, "corpus": "beta", "rows": 2}]

    # Every row: the two files are the raw files, one corpus after the other, byte for byte.
    everything = export.run_export(pipeline, "all")
    assert everything.source_path == os.path.join(pipeline.work_folder, "exports", "all", "all.jpn")
    for path, extension in ((everything.source_path, "jpn"), (everything.target_path, "zho")):
        assert read_bytes(path) == read_bytes(os.path.join(pipeline.raw_dir, f"alpha.{extension}")) + read_bytes(os.path.join(pipeline.raw_dir, f"beta.{extension}"))
    assert read_record(everything.record_path)["rows"] == 10


def test_a_carriage_return_in_a_row_stops_the_export():
    # Line 2 has a carriage return in its source: one row for the pipeline, two lines for training's reader.
    pairs = [("一行目", "第一行"), ("二行目の\r続き", "第二行"), ("三行目", "第三行")]
    pipeline = made_up_pipeline_from_pairs(pairs, [])
    work_folder = WorkFolder(pipeline.work_folder)
    atomic.atomic_write_text(work_folder.export_record("all"), "row_list: all\n")  # as if an earlier export had finished
    message = expect_error(ExportError, lambda: export.run_export(pipeline, "all"), "'jpn'", "file_id 1, line 2", "carriage return")
    assert "二行目" not in message and "続き" not in message  # the message holds no text of the data
    # No record, so the folder does not pass for a finished export, and no half-written file.
    assert not os.path.exists(work_folder.export_record("all"))
    assert [name for name in os.listdir(work_folder.export_dir("all")) if atomic.TEMPORARY_MARK in name] == []
    # In the target instead: the source is written, then the target stops it.
    on_target = made_up_pipeline_from_pairs([("一行目", "第一行"), ("二行目", "第二行"), ("三行目", "第三\r行")], [])
    expect_error(ExportError, lambda: export.run_export(on_target, "all"), "'zho'", "file_id 1, line 3")
    assert not os.path.exists(WorkFolder(on_target.work_folder).export_record("all"))
    # A Unicode line separator and a tab are text like any other: the row stays one line.
    kept = made_up_pipeline_from_pairs([("一行目 続き", "第一\t行"), ("二行目", "第二行")], [])
    summary = export.run_export(kept, "all")
    assert read_bytes(summary.source_path) == "一行目 続き\n二行目\n".encode("utf-8") and read_bytes(summary.target_path) == "第一\t行\n第二行\n".encode("utf-8")


def test_row_lists_that_cannot_be_exported():
    pipeline = made_up_scored_pipeline(FILTERS)
    work_folder = WorkFolder(pipeline.work_folder)
    # A filter that was not run.
    expect_error(rows.RowListError, lambda: export.run_export(pipeline, "quality/high"), "the filter has not been run")
    # A row list with a row that is in no shard (line 7 of alpha, which has six): made from another ingest.
    rows.write_row_list(work_folder.filter_row_list("quality", "high"), rows.row_keys([1, 1], [6, 7]))
    expect_error(ExportError, lambda: export.run_export(pipeline, "quality/high"), "holds 2 rows, but 1 of them", "another ingest")
    assert not os.path.exists(work_folder.export_dir("quality/high"))  # nothing was written
    # A row list without rows.
    rows.write_row_list(work_folder.filter_row_list("quality", "high"), rows.row_keys([], []))
    expect_error(ExportError, lambda: export.run_export(pipeline, "quality/high"), "holds no rows")
    # The job's command line refuses a name that is no row list of the pipeline, and says why.
    assert export.main([pipeline.path, "quality/absent"]) == 1 and export.main([pipeline.path, "all"]) == 0


def test_an_export_is_refused_while_a_filter_before_it_is_out_of_date():
    pipeline = made_up_scored_pipeline(FILTERS)
    flags = Flags(dry_run=True)
    name = "quality/high_and_short"
    expect_error(ConfigError, lambda: runner.launch_export(pipeline, "quality/absent", flags), "names no row list")
    expect_error(RunnerError, lambda: runner.launch_export(pipeline, name, flags), "does not exist yet")
    filtering.run_filter(pipeline, "lengths", "short")
    filtering.run_filter(pipeline, "quality", "high_and_short")
    launch = runner.launch_export(pipeline, name, flags)
    assert launch.mode == runner.SINGLE and launch.job_arguments[1:] == ["export", pipeline.path, name]
    assert runner.launch_export(pipeline, "all", flags).job_arguments[1:] == ["export", pipeline.path, "all"]
    assert runner.filters_not_up_to_date(pipeline, name) == [] and runner.filters_not_up_to_date(pipeline, "all") == []

    # The first filter of the chain has another threshold in the yaml than it ran with: it is named, the one after it is not yet.
    tighter = with_filter(pipeline, "lengths", "short", keep=[{"column": "source_characters", "at_most": 4}])
    assert runner.filters_not_up_to_date(tighter, name) == ["lengths/short: out of date (its parameters in the pipeline yaml changed)"]
    expect_error(RunnerError, lambda: runner.launch_export(tighter, name, flags), "not up to date", "lengths/short: out of date")
    # It is run again and keeps other rows (2 5 7 9): now the filter that read it is out of date.
    filtering.run_filter(tighter, "lengths", "short")
    assert runner.filters_not_up_to_date(tighter, name) == [f"{name}: out of date (its input 'lengths/short' changed after it ran)"]
    expect_error(RunnerError, lambda: runner.launch_export(tighter, name, flags), f"{name}: out of date")
    filtering.run_filter(tighter, "quality", "high_and_short")
    assert runner.launch_export(tighter, name, flags).mode == runner.SINGLE
    # Both changed in the yaml: both are named, the one to run first comes first.
    both = with_filter(tighter, "quality", "high_and_short", keep=[{"column": "score", "at_least": 7}])
    both = with_filter(both, "lengths", "short", keep=[{"column": "source_characters", "at_most": 3}])
    assert [line.split(":")[0] for line in runner.filters_not_up_to_date(both, name)] == ["lengths/short", name]
    # A filter that is not in the chain does not matter: quality/high was never run.
    assert runner.launch_export(tighter, "lengths/short", flags).mode == runner.SINGLE


def test_status_lists_the_exports():
    pipeline = made_up_scored_pipeline(FILTERS)
    work_folder = WorkFolder(pipeline.work_folder)
    assert runner.pipeline_status(pipeline).exports == () and "Exports" not in runner.format_status(runner.pipeline_status(pipeline))
    filtering.run_filter(pipeline, "quality", "high")
    export.run_export(pipeline, "quality/high")
    folder = work_folder.export_dir("quality/high")
    assert runner.pipeline_status(pipeline).exports == (runner.ExportStatus(folder, runner.UP_TO_DATE, "", "quality/high", 5),)
    assert f"\n\nExports\n  quality/high: 5 rows in {folder}; up to date" in runner.format_status(runner.pipeline_status(pipeline))

    # The filter is run again with another threshold and keeps rows 7 to 10: the files are those of the old row list.
    higher = with_filter(pipeline, "quality", "high", keep=[{"column": "score", "at_least": 7}])
    filtering.run_filter(higher, "quality", "high")
    reason = "its row list 'quality/high' changed after the export"
    assert runner.pipeline_status(higher).exports == (runner.ExportStatus(folder, runner.OUT_OF_DATE, reason, "quality/high", 5),)
    assert f"quality/high: 5 rows in {folder}; out of date ({reason})" in runner.format_status(runner.pipeline_status(higher))
    # Exported again: four rows, up to date.
    summary = export.run_export(higher, "quality/high")
    assert read_bytes(summary.source_path) == text_of([7, 8, 9, 10], made_up_source)
    assert runner.pipeline_status(higher).exports == (runner.ExportStatus(folder, runner.UP_TO_DATE, "", "quality/high", 4),)

    # The row list is gone; and an export that did not finish has no record.
    os.remove(work_folder.filter_row_list("quality", "high"))
    assert runner.pipeline_status(higher).exports[0].reason == "its row list 'quality/high' is no longer there"
    os.remove(work_folder.export_record("quality/high"))
    assert runner.pipeline_status(higher).exports == (runner.ExportStatus(folder, runner.NOT_FINISHED),)
    assert f"  {folder}: not finished (no export.yaml); export it again" in runner.format_status(runner.pipeline_status(higher))


def test_launch_export_runs_the_job():
    pipeline = made_up_scored_pipeline(FILTERS)
    filtering.run_filter(pipeline, "quality", "high")
    environment = {name: value for name, value in os.environ.items() if name not in ("SAMPLE", "DRYRUN") and not name.startswith("SLURM_")}

    def launch(*arguments, **flags):
        return subprocess.run(["bash", LAUNCH, *arguments], capture_output=True, text=True, env={**environment, **flags})

    process = launch("export", pipeline.path, "quality/high", LOCAL="1")
    assert process.returncode == 0, process.stderr[-2000:]
    work_folder = WorkFolder(pipeline.work_folder)
    assert read_bytes(work_folder.export_text("quality/high", "jpn")) == text_of([6, 7, 8, 9, 10], made_up_source)
    assert read_bytes(work_folder.export_text("quality/high", "zho")) == text_of([6, 7, 8, 9, 10], made_up_target)
    assert "Export of 'quality/high' of pipeline 'made_up': 5 rows" in process.stdout and work_folder.export_text("quality/high", "jpn") in process.stdout
    assert "作り物" not in process.stdout + process.stderr and "编造" not in process.stdout + process.stderr  # it prints no row
    status = launch("status", pipeline.path)
    assert f"quality/high: 5 rows in {work_folder.export_dir('quality/high')}; up to date" in status.stdout
    # As a job on the cluster: one sbatch command on the single-job resources; a wrong name is refused before it.
    dry = launch("export", pipeline.path, "quality/high", DRYRUN="1")
    assert dry.returncode == 0 and dry.stdout.startswith("sbatch ") and "--job-name=export" in dry.stdout and dry.stdout.rstrip().endswith("quality/high")
    refused = launch("export", pipeline.path, "quality/high_and_short", LOCAL="1")
    assert refused.returncode == 1 and "does not exist yet" in refused.stderr
    assert launch("export", pipeline.path, LOCAL="1").returncode == 2  # no row list named: the usage


if __name__ == "__main__":
    run_tests(globals())
