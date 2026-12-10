"""Tests for tools/compare_sample_with_full.py (features/17_dataset_preprocessing, todo J1).

Made-up files: 14 rows in the corpus ``alpha`` and 9 in ``beta``; the sample takes half of each,
rounded up (7 + 5 = 12 rows). Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/tools/test_compare_sample_with_full.py
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import config, ingest, store  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MADE_UP_CORPORA,
    compute_step,
    run_tests,
    write_made_up_raw_files,
    write_pipeline_yaml,
)
from dataset_preprocessing.tools import compare_sample_with_full as tool  # noqa: E402


def two_pipelines():
    """A made-up pipeline ingested and scored twice: as the sample and in full. Returns (yaml path, sample, full)."""
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    raw = {
        "name": "made_up",
        "raw_dir": write_made_up_raw_files({1: 14, 2: 9}),
        "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": 5,
        "sample": {"fraction": 0.5, "minimum_rows_per_corpus": 2, "seed": 1, "shard_size": 4},
        "report": {"sample_rows": 0, "length_bands": [10]},
        "single_job_slurm": dict(cpu),
        "files": [
            {"file_id": file_id, "corpus": corpus, "source": f"{corpus}.jpn", "target": f"{corpus}.zho"}
            for file_id, corpus in MADE_UP_CORPORA.items()
        ],
        "steps": [{"name": "quality", "type": "fake_score", "input": "all", "slurm": dict(cpu)}],
    }
    path = write_pipeline_yaml(raw)
    pipelines = []
    for sample in (True, False):
        pipeline = config.load_pipeline(path, sample=sample)
        ingest.ingest(pipeline)
        compute_step(pipeline, "quality")
        pipelines.append(pipeline)
    return path, pipelines[0], pipelines[1]


def test_same_values_in_both_pipelines():
    path, sample, full = two_pipelines()
    comparison = tool.compare(path, "quality")
    assert (comparison.sample_rows, comparison.found_in_full) == (12, 12) and comparison.same
    assert [column.column for column in comparison.columns] == ["score", "source_characters", "longer_side", "source_is_empty"]
    assert all((column.value_in_both, column.differ) == (12, 0) for column in comparison.columns)
    assert comparison.columns[0].largest_difference == 0.0 and comparison.columns[2].largest_difference is None
    assert tool.main([path, "quality"]) == 0
    text = tool.format_comparison(comparison, sample.name, full.name)
    assert "sampled rows: 12    found in the full pipeline: 12" in text and "SAME" in text
    assert "作り物" not in text and "编造" not in text  # counts only


def test_a_changed_value_and_a_missing_value_are_counted():
    path, sample, full = two_pipelines()
    # Change the values of one sampled row in the full pipeline: the first row of the full pipeline's shard 0,
    # (1,1)... unless the sample left it out, so take a row the sample holds.
    sample_folder, full_folder = store.WorkFolder(sample.work_folder), store.WorkFolder(full.work_folder)
    key = sample_folder.read_shard_rows(0)[:1]
    shard = next(shard for shard in full_folder.shard_indices() if key[0] in full_folder.read_shard_rows(shard))
    changed = {
        "score": np.array([2.5], dtype=np.float32),  # a fake score is below 1, so this differs by more than 1.5
        "source_characters": np.array([999], dtype=np.int32),
        "longer_side": np.array(["made-up label"], dtype=object),
        "source_is_empty": np.array([True]),
    }
    store.write_columns(full_folder, "quality", shard, key, changed, full.step("quality").fingerprint, seconds=0.0)
    comparison = tool.compare(path, "quality")
    assert not comparison.same and [column.differ for column in comparison.columns] == [1, 1, 1, 1]
    assert all(column.value_in_both == 12 for column in comparison.columns)
    assert comparison.columns[0].largest_difference > 1.5 and comparison.columns[1].largest_difference > 900
    assert tool.main([path, "quality"]) == 1

    # A step that was not run on every sampled row in the full pipeline: the missing values are counted, not ignored.
    path, sample, full = two_pipelines()
    full_folder = store.WorkFolder(full.work_folder)
    os.remove(full_folder.marker("quality", 0))  # shard 0 of the full pipeline now holds nothing
    in_shard_zero = int(np.isin(store.load_table(sample, ["quality.score"]).keys, full_folder.read_shard_rows(0)).sum())
    comparison = tool.compare(path, "quality")
    assert in_shard_zero > 0 and not comparison.same
    assert all((column.value_in_both, column.differ) == (12 - in_shard_zero, 0) for column in comparison.columns)
    assert "DIFFERENT" in tool.format_comparison(comparison, sample.name, full.name)


def test_a_row_without_a_number_in_both_is_the_same():
    # A value that is not a number (a ratio of a row with an empty side) in both pipelines is not a difference.
    path, sample, full = two_pipelines()
    key = store.WorkFolder(sample.work_folder).read_shard_rows(0)[:1]
    for pipeline in (sample, full):
        folder = store.WorkFolder(pipeline.work_folder)
        shard = next(shard for shard in folder.shard_indices() if key[0] in folder.read_shard_rows(shard))
        values = {
            "score": np.array([np.nan], dtype=np.float32),
            "source_characters": np.array([3], dtype=np.int32),
            "longer_side": np.array(["equal"], dtype=object),
            "source_is_empty": np.array([False]),
        }
        store.write_columns(folder, "quality", shard, key, values, pipeline.step("quality").fingerprint, seconds=0.0)
    comparison = tool.compare(path, "quality")
    assert comparison.same and comparison.columns[0].differ == 0 and comparison.columns[0].largest_difference == 0.0


def test_wrong_use_is_an_error_not_a_pass():
    path, _, _ = two_pipelines()
    assert tool.main([path]) == 2 and tool.main([path, "no_such_step"]) == 1


if __name__ == "__main__":
    run_tests(globals())
