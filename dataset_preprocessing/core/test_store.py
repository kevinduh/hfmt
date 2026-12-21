"""Tests for core/store.py and core/atomic.py.

Made-up rows and values only. Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_store.py
"""

import json
import os
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import atomic, config, rows, store  # noqa: E402
from dataset_preprocessing.core.store import DONE, MISSING, STALE, StoreError, WorkFolder  # noqa: E402
from dataset_preprocessing.core.testing_support import expect_error, make_steps_dir, pipeline_dict, run_tests  # noqa: E402

FINGERPRINT = "fingerprint-one"
OTHER_FINGERPRINT = "fingerprint-two"


def keys_of(*pairs):
    """Row keys of (file_id, line) pairs."""
    return rows.row_keys([pair[0] for pair in pairs], [pair[1] for pair in pairs])


def made_up_work_folder():
    """Two files in two shards. Shard 0: file 1 lines 1-4. Shard 1: file 1 line 5, file 2 lines 1-3."""
    work_folder = WorkFolder(tempfile.mkdtemp())
    work_folder.write_shard_rows(0, keys_of((1, 1), (1, 2), (1, 3), (1, 4)))
    work_folder.write_shard_rows(1, keys_of((1, 5), (2, 1), (2, 2), (2, 3)))
    work_folder.write_files_table(
        [
            store.CorpusFileRecord(1, "first_corpus", "first.jpn", "first.zho", 5),
            store.CorpusFileRecord(2, "second_corpus", "second.jpn", "second.zho", 3),
        ]
    )
    return work_folder


def temporary_files(folder):
    return [name for _, _, names in os.walk(folder) for name in names if atomic.TEMPORARY_MARK in name]


def test_layout_matches_the_plan():
    work_folder = WorkFolder("/made/up/work/pipeline")
    root = "/made/up/work/pipeline/"
    assert work_folder.pipeline_yaml == root + "pipeline.yaml" and work_folder.git_rev == root + "git_rev"
    assert work_folder.files_table == root + "shards/files.tsv" and work_folder.manifest == root + "shards/manifest.json"
    assert work_folder.shard_text(0, "jpn") == root + "shards/shard-00000.jpn"
    assert work_folder.shard_text(12, "zho") == root + "shards/shard-00012.zho"
    assert work_folder.shard_rows(0) == root + "shards/shard-00000.parquet"
    assert work_folder.columns("quality", 3) == root + "steps/quality/columns/shard-00003.parquet"
    assert work_folder.marker("quality", 3) == root + "steps/quality/columns/shard-00003.done.json"
    assert work_folder.logs_dir("quality") == root + "steps/quality/logs"
    assert work_folder.report_dir == root + "report"
    assert work_folder.filter_row_list("quality", "upper_half") == root + "steps/quality/filters/upper_half/kept.parquet"
    assert work_folder.filter_yaml("quality", "upper_half") == root + "steps/quality/filters/upper_half/filter.yaml"
    assert work_folder.exports_dir == root + "exports"
    assert work_folder.export_dir("quality/upper_half") == root + "exports/quality.upper_half"
    assert work_folder.export_text("quality/upper_half", "jpn") == root + "exports/quality.upper_half/quality.upper_half.jpn"
    assert work_folder.export_record("quality/upper_half") == root + "exports/quality.upper_half/export.yaml"
    assert work_folder.export_text("all", "zho") == root + "exports/all/all.zho"


def test_shards_and_files_table():
    work_folder = made_up_work_folder()
    assert work_folder.shard_indices() == [0, 1]
    # a shard's rows come back in the order they were written (the order of its text lines)
    assert work_folder.read_shard_rows(1).tolist() == keys_of((1, 5), (2, 1), (2, 2), (2, 3)).tolist()
    assert work_folder.all_row_keys().size == 8
    records = work_folder.read_files_table()
    assert [(r.file_id, r.corpus, r.source, r.target, r.lines) for r in records] == [
        (1, "first_corpus", "first.jpn", "first.zho", 5),
        (2, "second_corpus", "second.jpn", "second.zho", 3),
    ]
    with open(work_folder.files_table, encoding="utf-8") as handle:
        assert handle.readline() == "file_id\tcorpus\tsource\ttarget\tlines\n"
    expect_error(StoreError, lambda: work_folder.read_shard_rows(7), "not ingested")
    expect_error(StoreError, lambda: WorkFolder(tempfile.mkdtemp()).shard_indices(), "Nothing has been ingested")
    expect_error(StoreError, lambda: WorkFolder(tempfile.mkdtemp()).read_files_table(), "Nothing has been ingested")


def test_atomic_write_keeps_the_old_file_when_killed_before_the_rename():
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "values.json")
    atomic.atomic_write_json(path, {"version": "old"})

    real_replace = os.replace

    def killed(source, destination):
        raise KeyboardInterrupt("the job was killed before the rename")

    os.replace = killed
    try:
        expect_error(KeyboardInterrupt, lambda: atomic.atomic_write_json(path, {"version": "new"}))
    finally:
        os.replace = real_replace
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == {"version": "old"}  # the old file is whole
    assert not temporary_files(folder)

    # the same for a failure while writing, and for a Parquet file
    def failing_write(temporary_path):
        with open(temporary_path, "w", encoding="utf-8") as handle:
            handle.write("half a fi")
        raise OSError("disk full")

    expect_error(OSError, lambda: atomic.atomic_write(path, failing_write), "disk full")
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == {"version": "old"}
    assert not temporary_files(folder)
    atomic.atomic_write_json(path, {"version": "new"})
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == {"version": "new"}


def test_a_killed_columns_write_leaves_the_previous_shard_and_marker():
    work_folder = made_up_work_folder()
    first = keys_of((1, 1), (1, 2))
    store.write_columns(work_folder, "quality", 0, first, {"score": np.array([0.1, 0.2])}, FINGERPRINT, seconds=1.0)
    marker_before = store.read_marker(work_folder, "quality", 0)

    real_replace = os.replace

    def killed(source, destination):
        raise KeyboardInterrupt("the job was killed before the rename")

    os.replace = killed
    try:
        expect_error(
            KeyboardInterrupt,
            lambda: store.write_columns(
                work_folder, "quality", 0, keys_of((1, 3)), {"score": np.array([0.3])}, FINGERPRINT, seconds=1.0
            ),
        )
    finally:
        os.replace = real_replace
    found = store.read_columns(work_folder, "quality", 0, FINGERPRINT)
    assert found.keys.tolist() == first.tolist() and found.columns["score"].tolist() == [0.1, 0.2]
    assert store.read_marker(work_folder, "quality", 0) == marker_before
    assert not temporary_files(work_folder.root)

    # a leftover temporary file (a job killed outright) is ignored by every reader
    leftover = work_folder.columns("quality", 0) + atomic.TEMPORARY_MARK + "0123"
    with open(leftover, "w", encoding="utf-8") as handle:
        handle.write("half a file")
    leftover_shard = work_folder.shard_rows(5) + atomic.TEMPORARY_MARK + "0123"
    with open(leftover_shard, "w", encoding="utf-8") as handle:
        handle.write("half a file")
    assert work_folder.shard_indices() == [0, 1]
    assert store.read_columns(work_folder, "quality", 0, FINGERPRINT).keys.tolist() == first.tolist()

    # a shard file without a marker (killed between the rename and the marker) holds nothing
    os.remove(work_folder.marker("quality", 0))
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == MISSING
    assert store.read_columns(work_folder, "quality", 0, FINGERPRINT) is None
    assert store.rows_with_value(work_folder, "quality", 0, FINGERPRINT).size == 0


def test_marker_and_states():
    work_folder = made_up_work_folder()
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == MISSING
    assert store.read_marker(work_folder, "quality", 0) is None
    assert store.read_columns(work_folder, "quality", 0, FINGERPRINT) is None

    os.environ["SLURM_ARRAY_JOB_ID"], os.environ["SLURM_ARRAY_TASK_ID"] = "4242", "3"
    try:
        keys = keys_of((1, 1), (1, 2), (1, 3), (1, 4))
        returned = store.write_columns(
            work_folder, "quality", 0, keys, {"score": np.array([0.1, 0.2, 0.3, 0.4])}, FINGERPRINT, seconds=2.5
        )
    finally:
        del os.environ["SLURM_ARRAY_JOB_ID"], os.environ["SLURM_ARRAY_TASK_ID"]
    marker = store.read_marker(work_folder, "quality", 0)
    assert marker == returned
    assert marker["rows_with_value"] == 4 and marker["rows_computed"] == 4 and marker["seconds"] == 2.5
    assert marker["fingerprint"] == FINGERPRINT and marker["job_id"] == "4242" and marker["task_id"] == "3"
    assert marker["host"] and marker["written_at"]
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == DONE
    assert store.shard_state(work_folder, "quality", 1, FINGERPRINT) == MISSING  # the other shard is untouched


def test_partial_shards_are_merged():
    work_folder = made_up_work_folder()
    # the first run scores two rows of the shard, given out of shard order
    store.write_columns(
        work_folder, "quality", 0, keys_of((1, 4), (1, 2)),
        {"score": np.array([0.4, 0.2]), "label": np.array(["four", "two"], dtype=object)}, FINGERPRINT, seconds=1.0,
    )
    found = store.read_columns(work_folder, "quality", 0, FINGERPRINT)
    assert found.keys.tolist() == keys_of((1, 2), (1, 4)).tolist()  # stored in the shard's order
    assert found.columns["score"].tolist() == [0.2, 0.4] and found.columns["label"].tolist() == ["two", "four"]
    assert store.rows_with_value(work_folder, "quality", 0, FINGERPRINT).tolist() == keys_of((1, 2), (1, 4)).tolist()
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == DONE  # valid, though not every row has a value

    # a second run on more rows adds only the new ones; the earlier values are kept
    marker = store.write_columns(
        work_folder, "quality", 0, keys_of((1, 1), (1, 3)),
        {"score": np.array([0.1, 0.3]), "label": np.array(["one", "three"], dtype=object)}, FINGERPRINT, seconds=1.0,
    )
    assert marker["rows_with_value"] == 4 and marker["rows_computed"] == 2
    found = store.read_columns(work_folder, "quality", 0, FINGERPRINT)
    assert found.keys.tolist() == keys_of((1, 1), (1, 2), (1, 3), (1, 4)).tolist()
    assert found.columns["score"].tolist() == [0.1, 0.2, 0.3, 0.4]
    assert found.columns["label"].tolist() == ["one", "two", "three", "four"]

    # the file itself carries file_id and line next to the step's columns
    table = pq.read_table(work_folder.columns("quality", 0))
    assert table.column_names == ["file_id", "line", "score", "label"]
    assert table.column("line").to_pylist() == [1, 2, 3, 4]

    # a row given again takes the new value
    store.write_columns(
        work_folder, "quality", 0, keys_of((1, 2)),
        {"score": np.array([0.9]), "label": np.array(["two again"], dtype=object)}, FINGERPRINT, seconds=1.0,
    )
    found = store.read_columns(work_folder, "quality", 0, FINGERPRINT)
    assert found.columns["score"].tolist() == [0.1, 0.9, 0.3, 0.4] and found.keys.size == 4

    # reading only some columns, or only the rows
    only_score = store.read_columns(work_folder, "quality", 0, FINGERPRINT, columns=["score"])
    assert list(only_score.columns) == ["score"]
    expect_error(StoreError, lambda: store.read_columns(work_folder, "quality", 0, FINGERPRINT, columns=["absent"]))


def test_write_columns_refuses_what_does_not_fit():
    work_folder = made_up_work_folder()
    write = lambda keys, columns: store.write_columns(work_folder, "quality", 0, keys, columns, FINGERPRINT, seconds=1.0)  # noqa: E731
    expect_error(StoreError, lambda: write(keys_of((2, 1)), {"score": np.array([0.5])}), "not rows of the shard")
    expect_error(StoreError, lambda: write(keys_of((1, 1), (1, 2)), {"score": np.array([0.5])}), "1 values for 2 rows")
    expect_error(StoreError, lambda: write(keys_of((1, 1), (1, 1)), {"score": np.array([0.5, 0.6])}), "given twice")
    expect_error(StoreError, lambda: write(keys_of((1, 1)), {"line": np.array([1])}), "cannot be called 'line'")
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == MISSING  # nothing was written
    write(keys_of((1, 1)), {"score": np.array([0.5])})
    expect_error(StoreError, lambda: write(keys_of((1, 2)), {"other": np.array([0.5])}), "holds the columns ['score']")


def test_stale_shards_are_detected_and_not_merged():
    work_folder = made_up_work_folder()
    store.write_columns(work_folder, "quality", 0, keys_of((1, 1), (1, 2)), {"score": np.array([0.1, 0.2])}, FINGERPRINT, 1.0)
    # the checkpoint changes: the same file is now stale, and holds no values for the new fingerprint
    assert store.shard_state(work_folder, "quality", 0, OTHER_FINGERPRINT) == STALE
    assert store.rows_with_value(work_folder, "quality", 0, OTHER_FINGERPRINT).size == 0
    assert store.read_columns(work_folder, "quality", 0, OTHER_FINGERPRINT) is None
    assert store.read_columns(work_folder, "quality", 0).keys.size == 2  # without a fingerprint: whatever is there
    expect_error(
        StoreError,
        lambda: store.write_columns(work_folder, "quality", 0, keys_of((1, 3)), {"score": np.array([0.3])}, OTHER_FINGERPRINT, 1.0),
        "--rerun-stale",
    )
    # recomputing replaces the file: the old checkpoint's values are gone
    store.write_columns(
        work_folder, "quality", 0, keys_of((1, 3)), {"score": np.array([0.3])}, OTHER_FINGERPRINT, 1.0, replace=True
    )
    assert store.shard_state(work_folder, "quality", 0, OTHER_FINGERPRINT) == DONE
    assert store.shard_state(work_folder, "quality", 0, FINGERPRINT) == STALE
    found = store.read_columns(work_folder, "quality", 0, OTHER_FINGERPRINT)
    assert found.keys.tolist() == keys_of((1, 3)).tolist() and found.columns["score"].tolist() == [0.3]


def test_a_misaligned_file_is_refused():
    work_folder = made_up_work_folder()
    store.write_columns(work_folder, "quality", 0, keys_of((1, 1), (1, 2)), {"score": np.array([0.1, 0.2])}, FINGERPRINT, 1.0)
    path = work_folder.columns("quality", 0)

    def overwrite(pairs):
        table = rows.row_table(keys_of(*pairs)).append_column("score", pa.array([0.5] * len(pairs)))
        pq.write_table(table, path)

    overwrite([(1, 1), (2, 1)])  # a row of another shard: the file belongs to other text
    expect_error(StoreError, lambda: store.read_columns(work_folder, "quality", 0, FINGERPRINT), "not rows of the shard")
    overwrite([(1, 2), (1, 1)])  # the shard's rows, in another order
    expect_error(StoreError, lambda: store.read_columns(work_folder, "quality", 0, FINGERPRINT), "not in the shard's order")
    overwrite([(1, 1), (1, 1)])  # a row twice
    expect_error(StoreError, lambda: store.read_columns(work_folder, "quality", 0, FINGERPRINT), "repeated")
    overwrite([(1, 1), (1, 3)])  # a subset in shard order is fine
    assert store.read_columns(work_folder, "quality", 0, FINGERPRINT).keys.tolist() == keys_of((1, 1), (1, 3)).tolist()


def test_load_table_across_two_steps():
    work_folder = made_up_work_folder()
    # 'lengths' has every row; 'quality' has some rows of shard 0 and none of shard 1
    store.write_columns(
        work_folder, "lengths", 0, keys_of((1, 1), (1, 2), (1, 3), (1, 4)),
        {"characters": np.array([11, 12, 13, 14]), "is_empty": np.array([False, True, False, False])}, FINGERPRINT, 1.0,
    )
    store.write_columns(
        work_folder, "lengths", 1, keys_of((1, 5), (2, 1), (2, 2), (2, 3)),
        {"characters": np.array([15, 21, 22, 23]), "is_empty": np.array([False, False, False, True])}, FINGERPRINT, 1.0,
    )
    store.write_columns(
        work_folder, "quality", 0, keys_of((1, 2), (1, 4)),
        {"score": np.array([0.2, 0.4]), "label": np.array(["two", "four"], dtype=object)}, FINGERPRINT, 1.0,
    )

    table = store.load_table(work_folder, ["lengths.characters", "quality.score", "quality.label", "lengths.is_empty"])
    assert len(table) == 8
    # ingest order, with the row id and the corpus name of every row
    assert table.file_id.tolist() == [1, 1, 1, 1, 1, 2, 2, 2] and table.line.tolist() == [1, 2, 3, 4, 5, 1, 2, 3]
    assert table.corpus.tolist() == ["first_corpus"] * 5 + ["second_corpus"] * 3
    assert table.columns["lengths.characters"].tolist() == [11, 12, 13, 14, 15, 21, 22, 23]
    assert table.columns["lengths.is_empty"].tolist() == [False, True, False, False, False, False, False, True]
    assert table.present["lengths.characters"].all() and table.coverage("lengths.characters") == 8
    # rows the second step was not run on have no value, and the table says so
    assert table.present["quality.score"].tolist() == [False, True, False, True, False, False, False, False]
    assert table.coverage("quality.score") == 2
    score = table.columns["quality.score"]
    assert score[[1, 3]].tolist() == [0.2, 0.4] and np.isnan(score[[0, 2, 4, 5, 6, 7]]).all()
    assert table.columns["quality.label"].tolist() == [None, "two", None, "four", None, None, None, None]

    # a row list by name, by several names, and as row keys
    rows.write_row_list(work_folder.filter_row_list("lengths", "basic"), keys_of((1, 2), (1, 5), (2, 3)))
    rows.write_row_list(work_folder.filter_row_list("quality", "pool"), keys_of((2, 3), (1, 2), (1, 1)))
    by_name = store.load_table(work_folder, ["lengths.characters", "quality.score"], rows="lengths/basic")
    assert by_name.line.tolist() == [2, 5, 3] and by_name.file_id.tolist() == [1, 1, 2]
    assert by_name.columns["lengths.characters"].tolist() == [12, 15, 23]
    assert by_name.present["quality.score"].tolist() == [True, False, False]
    both = store.load_table(work_folder, ["lengths.characters"], rows=["lengths/basic", "quality/pool"])
    assert both.columns["lengths.characters"].tolist() == [12, 23]
    by_keys = store.load_table(work_folder, ["lengths.characters"], rows=keys_of((2, 2), (1, 1)))
    assert by_keys.columns["lengths.characters"].tolist() == [11, 22]  # ingest order, not the order given
    no_columns = store.load_table(work_folder, [], rows="quality/pool")
    assert len(no_columns) == 3 and no_columns.corpus.tolist() == ["first_corpus", "first_corpus", "second_corpus"]

    # a column that no row has yet, and bad names
    absent = store.load_table(work_folder, ["later.score"])
    assert absent.coverage("later.score") == 0 and len(absent.columns["later.score"]) == 8
    expect_error(StoreError, lambda: store.load_table(work_folder, ["characters"]), "<step>.<column>")
    expect_error(StoreError, lambda: store.load_table(work_folder, ["lengths.absent"]))


def test_load_table_with_a_config_leaves_out_stale_values():
    steps_dir = make_steps_dir()
    work_dir = tempfile.mkdtemp()
    pipeline = config.parse_pipeline(pipeline_dict(work_dir=work_dir), sample=False, steps_dir=steps_dir)
    work_folder = WorkFolder(pipeline.work_folder)
    work_folder.write_shard_rows(0, keys_of((1, 1), (1, 2)))
    work_folder.write_files_table([store.CorpusFileRecord(1, "first_corpus", "first.jpn", "first.zho", 2)])
    quality = pipeline.step("quality")
    store.write_columns(work_folder, "quality", 0, keys_of((1, 1), (1, 2)), {"score": np.array([0.1, 0.2])}, quality.fingerprint, 1.0)
    assert store.load_table(pipeline, ["quality.score"]).coverage("quality.score") == 2

    # the yaml now names another checkpoint: the stored scores are stale and are not returned
    raw = pipeline_dict(work_dir=work_dir)
    raw["steps"][1]["model"] = "made-up/other-checkpoint"
    changed = config.parse_pipeline(raw, sample=False, steps_dir=steps_dir)
    assert store.load_table(changed, ["quality.score"]).coverage("quality.score") == 0
    assert store.load_table(work_folder, ["quality.score"]).coverage("quality.score") == 2  # no config: no check


if __name__ == "__main__":
    run_tests(globals())
