"""End-to-end tests through launch.sh, without Slurm.

Every command is ``bash dataset_preprocessing/launch.sh ...`` with ``LOCAL=1``, on made-up files and
the ``fake_score`` step: 14 rows in the corpus ``alpha`` (file 1) and 9 in ``beta`` (file 2), in
shards of 5:

    shard 0: (1,1)-(1,5)   shard 1: (1,6)-(1,10)   shard 2: (1,11)-(1,14), (2,1)
    shard 3: (2,2)-(2,6)   shard 4: (2,7)-(2,9)

The expected value of every row is worked out from its row id alone
(``testing_support.expected_fake_values``), so a value stored with the wrong row fails a test.

It needs the CPU environment installed (launch.sh runs in it). Run standalone inside that
environment (it also runs under pytest):
    python dataset_preprocessing/core/test_end_to_end.py
"""

import glob
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import config, rows, runner, store  # noqa: E402
from dataset_preprocessing.core.step import load_step  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MADE_UP_CORPORA,
    expected_fake_values,
    reload_with,
    run_tests,
    step_entry,
    write_made_up_raw_files,
    write_pipeline_yaml,
)

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAUNCH = os.path.join(REPOSITORY, "dataset_preprocessing", "launch.sh")
JOB = os.path.join(REPOSITORY, "dataset_preprocessing", "job.sh")
ALL_ROWS = [(1, line) for line in range(1, 15)] + [(2, line) for line in range(1, 10)]
SHARD_SIZES = [5, 5, 5, 5, 3]
MADE_UP_TEXT = ("作り物", "编造")  # in every made-up sentence: must never show up in a log or on the terminal
FLAGS = ("SAMPLE", "DRYRUN", "LOCAL", "LOCAL_WORKERS", "LIMIT_SHARDS", "FAKE_SCORE_FAIL_SHARDS", "FAKE_SCORE_KILL_ON_CALL")


def new_pipeline_yaml():
    """A made-up pipeline of 23 rows with two fake_score steps; returns the yaml's path."""
    cpu = {"partition": "cpu", "time": "1:00:00", "mem_gb": 4, "cpus": 1}
    gpu = {"partition": "gpu", "gres": "gpu:a100:1", "time": "1:00:00", "mem_gb": 8, "cpus": 2}
    raw = {
        "name": "made_up_end_to_end",
        "raw_dir": write_made_up_raw_files({1: 14, 2: 9}),
        "work_dir": tempfile.mkdtemp(prefix="work_"),
        "source_language": "jpn",
        "target_language": "zho",
        "shard_size": 5,
        "sample": {"fraction": 0.5, "minimum_rows_per_corpus": 2, "seed": 1, "shard_size": 4},
        "report": {"length_bands": [10]},
        "single_job_slurm": dict(cpu),
        "files": [
            {"file_id": file_id, "corpus": corpus, "source": f"{corpus}.jpn", "target": f"{corpus}.zho"}
            for file_id, corpus in MADE_UP_CORPORA.items()
        ],
        "steps": [
            {"name": "quality", "type": "fake_score", "input": "all", "slurm": dict(gpu), "array_tasks": 2,
             "filters": {"upper_half": {"input": "all", "keep": [{"column": "score", "drop_bottom_fraction": 0.5}]}}},
            {"name": "second", "type": "fake_score", "model": "another-made-up-model", "input": "quality/upper_half",
             "slurm": dict(cpu)},
        ],
    }
    return write_pipeline_yaml(raw)


def launch(*arguments, expect=0, script=LAUNCH, **flags):
    """Run launch.sh with LOCAL=1 (unless told otherwise) and the given environment flags; returns the finished process."""
    environment = {name: value for name, value in os.environ.items() if name not in FLAGS and not name.startswith("SLURM_")}
    environment["LOCAL"] = "1"
    for name, value in flags.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = str(value)
    process = subprocess.run(["bash", script, *arguments], capture_output=True, text=True, env=environment)
    assert process.returncode == expect, f"launch.sh {' '.join(arguments)} exited {process.returncode}:\n{process.stdout}\n{process.stderr}"
    for text in MADE_UP_TEXT:  # nothing a launch prints holds a sentence
        assert text not in process.stdout and text not in process.stderr
    return process


def stored(pipeline, step_name):
    """{(file_id, line): (score, source_characters)} for every row of the step that has a value."""
    table = store.load_table(pipeline, [f"{step_name}.score", f"{step_name}.source_characters"])
    present = table.present[f"{step_name}.score"]
    return {
        (int(file_id), int(line)): (table.columns[f"{step_name}.score"][position], int(table.columns[f"{step_name}.source_characters"][position]))
        for position, (file_id, line) in enumerate(zip(table.file_id, table.line))
        if present[position]
    }


def expected(row_ids, model="made-up-model"):
    return {row: expected_fake_values(row, model) for row in row_ids}


def markers(pipeline, step_name):
    """The shards of a step that have a done-marker."""
    work_folder = store.WorkFolder(pipeline.work_folder)
    return [shard for shard in work_folder.shard_indices() if store.read_marker(work_folder, step_name, shard) is not None]


def plans(pipeline, step_name):
    """The plan files of a step's launches, oldest first."""
    logs = store.WorkFolder(pipeline.work_folder).logs_dir(step_name)
    return [runner.read_plan(path) for path in sorted(glob.glob(os.path.join(logs, "compute-*.json")), key=os.path.getmtime)]


def upper_half(row_ids, model="made-up-model"):
    """The rows drop_bottom_fraction 0.5 must keep: drop floor(0.5 * n) lowest, keep ties with the threshold."""
    scores = {row: expected_fake_values(row, model)[0] for row in row_ids}
    threshold = sorted(scores.values())[math.floor(0.5 * len(scores))]
    return sorted(row for row, score in scores.items() if score >= threshold)


def test_killed_run_resumes_with_only_the_missing_shards():
    yaml_path = new_pipeline_yaml()
    pipeline = config.load_pipeline(yaml_path, sample=False)
    work_folder = store.WorkFolder(pipeline.work_folder)
    step = load_step(pipeline.step("quality"), pipeline)
    launch("ingest", yaml_path)

    # One process that is killed (SIGKILL) at the start of its third shard.
    printed = launch("compute", yaml_path, "quality", LOCAL_WORKERS=1, FAKE_SCORE_KILL_ON_CALL=3, expect=1).stderr
    assert "task 0 FAILED" in printed
    assert markers(pipeline, "quality") == [0, 1] and sorted(step.compute_calls()) == [(0, 5), (1, 5)]
    assert stored(pipeline, "quality") == expected(ALL_ROWS[:10])
    columns_folder = os.path.dirname(work_folder.columns("quality", 0))
    assert sorted(os.listdir(columns_folder)) == [
        "shard-00000.done.json", "shard-00000.parquet", "shard-00001.done.json", "shard-00001.parquet",
    ]  # no half-written file, no failure marker: the shard it was on simply has nothing
    status = launch("status", yaml_path).stdout
    assert "shards: 2 done, 0 stale, 0 failed, 3 pending" in status and "10 of 23 input rows have a value" in status

    # The same command again: only the three missing shards are planned and computed.
    launch("compute", yaml_path, "quality", LOCAL_WORKERS=2)
    assert sorted(step.compute_calls()) == list(enumerate(SHARD_SIZES))  # every shard exactly once over both runs
    first, second = plans(pipeline, "quality")
    assert first["tasks"] == [[0, 1, 2, 3, 4]]
    assert sorted(shard for share in second["tasks"] for shard in share) == [2, 3, 4] and second["rows_pending"] == 13
    assert stored(pipeline, "quality") == expected(ALL_ROWS)

    # A third time there is nothing to do: no plan, no call.
    assert "Nothing to compute" in launch("compute", yaml_path, "quality").stderr
    assert len(plans(pipeline, "quality")) == 2 and len(step.compute_calls()) == 5


def test_job_script_refuses_what_it_cannot_run():
    def job(folder, *arguments):
        process = subprocess.run(["bash", JOB, *arguments], capture_output=True, text=True, cwd=folder)
        return process.returncode, process.stderr

    nowhere = tempfile.mkdtemp(prefix="nowhere_")
    assert job(REPOSITORY, nowhere)[0] == 2  # no module
    code, message = job(REPOSITORY, nowhere, "worker", "no_plan.json")
    assert code == 1 and "there is no environment at" in message
    code, message = job(nowhere, nowhere, "worker", "no_plan.json")  # started outside the repo folder
    assert code == 1 and "is not the repo folder" in message


def test_a_job_runs_the_code_of_the_checkout_it_was_launched_from():
    # A second checkout: a copy of the package whose worker marks every line it prints.
    checkout = tempfile.mkdtemp(prefix="checkout_")
    package = os.path.join(checkout, "dataset_preprocessing")
    original = os.path.join(REPOSITORY, "dataset_preprocessing")
    shutil.copytree(original, package, ignore=shutil.ignore_patterns("__pycache__", "env"))
    if os.path.isdir(os.path.join(original, "core", "env")):  # the copy uses this repo's CPU environment
        os.symlink(os.path.join(original, "core", "env"), os.path.join(package, "core", "env"))
    worker_file = os.path.join(package, "core", "worker.py")
    with open(worker_file, encoding="utf-8") as handle:
        code = handle.read()
    marked = code.replace("    print(message, flush=True)", '    print("from-the-copy " + message, flush=True)')
    assert marked != code
    with open(worker_file, "w", encoding="utf-8") as handle:
        handle.write(marked)

    # Launched from the copy, with HFMT_ROOT naming this repo (as a shell profile might): the copy's worker runs.
    yaml_path = new_pipeline_yaml()
    pipeline = config.load_pipeline(yaml_path, sample=False)
    copy_launch = os.path.join(package, "launch.sh")
    launch("ingest", yaml_path, script=copy_launch, HFMT_ROOT=REPOSITORY)
    launch("compute", yaml_path, "quality", script=copy_launch, HFMT_ROOT=REPOSITORY)
    (log,) = glob.glob(os.path.join(store.WorkFolder(pipeline.work_folder).logs_dir("quality"), "*.log"))
    with open(log, encoding="utf-8") as handle:
        lines = [line for line in handle if "worker:" in line]
    assert lines and all(line.startswith("from-the-copy worker:") for line in lines), lines
    command = shlex.split(launch("compute", yaml_path, "second", "--rows", "all", DRYRUN=1, script=copy_launch).stdout)
    assert command[1] == f"--chdir={checkout}" and os.path.join(package, "job.sh") in command


def test_failed_shard_fails_the_launch_and_is_redone():
    yaml_path = new_pipeline_yaml()
    pipeline = config.load_pipeline(yaml_path, sample=False)
    launch("ingest", yaml_path)

    printed = launch("compute", yaml_path, "quality", LOCAL_WORKERS=2, FAKE_SCORE_FAIL_SHARDS=3, expect=1).stderr
    assert printed.count("FAILED") == 1 and printed.count("finished") == 1  # the other task is not affected
    assert markers(pipeline, "quality") == [0, 1, 2, 4]
    status = launch("status", yaml_path).stdout
    assert "shards: 4 done, 0 stale, 1 failed, 0 pending" in status and "18 of 23 input rows have a value" in status
    assert "failed: shard 3: RuntimeError: a made-up failure of shard 3" in status
    logs = glob.glob(os.path.join(store.WorkFolder(pipeline.work_folder).logs_dir("quality"), "*.log"))
    with_traceback = [path for path in logs if "Traceback" in open(path, encoding="utf-8").read()]
    assert len(logs) == 2 and len(with_traceback) == 1

    launch("compute", yaml_path, "quality", LOCAL_WORKERS=2)
    assert "shards: 5 done, 0 stale, 0 failed, 0 pending" in launch("status", yaml_path).stdout
    assert plans(pipeline, "quality")[-1]["tasks"] == [[3]]
    assert stored(pipeline, "quality") == expected(ALL_ROWS)


def test_larger_input_then_another_checkpoint():
    yaml_path = new_pipeline_yaml()
    pipeline = config.load_pipeline(yaml_path, sample=False)
    launch("ingest", yaml_path)
    launch("compute", yaml_path, "quality", LOCAL_WORKERS=2)
    assert "does not exist yet" in launch("compute", yaml_path, "second", expect=1).stderr  # its input filter was not run
    launch("filter", yaml_path, "quality", "upper_half")
    kept = upper_half(ALL_ROWS)
    second = load_step(pipeline.step("second"), pipeline)

    # 'second' on its own input, the 12 rows of quality/upper_half ...
    launch("compute", yaml_path, "second")
    assert stored(pipeline, "second") == expected(kept, "another-made-up-model")
    assert sum(rows_computed for _, rows_computed in second.compute_calls()) == 12
    # ... then on all rows: only the 11 rows without a value are computed, and every value is its own row's.
    launch("compute", yaml_path, "second", "--rows", "all", LOCAL_WORKERS=3)
    assert sum(rows_computed for _, rows_computed in second.compute_calls()) == 23
    rows_per_shard = {}
    for shard, rows_computed in second.compute_calls():
        rows_per_shard[shard] = rows_per_shard.get(shard, 0) + rows_computed
    assert [rows_per_shard[shard] for shard in range(5)] == SHARD_SIZES
    assert stored(pipeline, "second") == expected(ALL_ROWS, "another-made-up-model")
    status = launch("status", yaml_path).stdout.split("Step 'second'")[1]
    assert "12 of 12 input rows have a value (100.0%)" in status and "23 rows have a value in all" in status

    # Another checkpoint for 'quality' under the same step name: its shards are stale and the step is refused.
    quality = load_step(pipeline.step("quality"), pipeline)
    calls_before = quality.compute_calls()
    changed = reload_with(pipeline, lambda raw: step_entry(raw, "quality").update(model="a-third-made-up-model"))
    printed = launch("compute", changed.path, "quality", expect=1).stderr
    assert "5 shard(s) were made by another checkpoint or precision" in printed and "--rerun-stale" in printed
    assert quality.compute_calls() == calls_before
    status = launch("status", changed.path).stdout.split("Step 'second'")[0]
    assert "shards: 0 done, 5 stale, 0 failed, 0 pending" in status and "0 of 23 input rows have a value" in status
    assert stored(changed, "quality") == {}  # stale values are not read

    # --rerun-stale recomputes them with the new checkpoint; the filter made from the old scores is out of date.
    launch("compute", changed.path, "quality", "--rerun-stale", LOCAL_WORKERS=2)
    assert stored(changed, "quality") == expected(ALL_ROWS, "a-third-made-up-model")
    assert len(quality.compute_calls()) == len(calls_before) + 5
    status = launch("status", changed.path).stdout.split("Step 'second'")[0]
    assert "shards: 5 done, 0 stale, 0 failed, 0 pending" in status
    assert "filter upper_half: 12 kept of 23; out of date (the checkpoint or precision of step 'quality'" in status
    launch("filter", changed.path, "quality", "upper_half")
    kept_now = rows.read_row_list(store.WorkFolder(changed.work_folder).filter_row_list("quality", "upper_half"))
    file_id, line = rows.split_row_keys(kept_now)
    assert sorted(zip(file_id.tolist(), line.tolist())) == upper_half(ALL_ROWS, "a-third-made-up-model")
    status = launch("status", changed.path).stdout
    assert "filter upper_half: 12 kept of 23; up to date" in status
    # 'second' took quality/upper_half as its input: that row list changed, and its rows all have a value already.
    assert "12 of 12 input rows have a value" in status.split("Step 'second'")[1]


def test_sample_has_its_own_work_folder():
    yaml_path = new_pipeline_yaml()
    pipeline = config.load_pipeline(yaml_path, sample=False)
    sample = config.load_pipeline(yaml_path, sample=True)
    assert sample.work_folder == pipeline.work_folder + "_sample"

    printed = launch("ingest", yaml_path, SAMPLE=1).stdout
    assert "made_up_end_to_end_sample" in printed and "rows: 12" in printed  # half of 14 and of 9, rounded up: 7 + 5
    launch("compute", yaml_path, "quality", SAMPLE=1, LOCAL_WORKERS=2)
    launch("report", yaml_path, SAMPLE=1)
    launch("filter", yaml_path, "quality", "upper_half", SAMPLE=1)
    assert not os.path.exists(pipeline.work_folder)  # the full pipeline's folder was never touched

    values = stored(sample, "quality")
    assert len(values) == 12 and values == expected(sorted(values))  # sampled rows keep their row ids and their text
    assert sum(1 for file_id, _ in values if file_id == 1) == 7
    (plan,) = plans(sample, "quality")
    assert plan["sample"] is True and plan["pipeline"] == "made_up_end_to_end_sample"
    sample_folder = store.WorkFolder(sample.work_folder)
    assert rows.read_row_list(sample_folder.filter_row_list("quality", "upper_half")).size == 6  # 12 rows: the 6 lowest are dropped
    status = launch("status", yaml_path, SAMPLE=1).stdout
    assert "Pipeline 'made_up_end_to_end_sample'" in status and "12 of 12 input rows have a value" in status
    assert "has not been ingested" in launch("status", yaml_path, expect=1).stderr  # without SAMPLE=1: the full pipeline

    # A job is told on its command line that it addresses the sample; SAMPLE=1 need not reach it.
    assert os.environ.get("SAMPLE") is None, "run this test without SAMPLE=1"
    import shutil

    from dataset_preprocessing.core import filtering, ingest, report

    filter_folder = sample_folder.filter_dir("quality", "upper_half")
    shutil.rmtree(filter_folder)
    shutil.rmtree(sample_folder.report_dir)
    assert filtering.main([yaml_path, "quality", "upper_half", "--sample"]) == 0 and os.path.isdir(filter_folder)
    assert report.main([yaml_path, "--sample"]) == 0 and os.path.isfile(os.path.join(sample_folder.report_dir, "statistics.json"))
    assert ingest.main([yaml_path, "--sample"]) == 1  # the sample is ingested already; the full pipeline is not
    assert not os.path.exists(pipeline.work_folder)


if __name__ == "__main__":
    run_tests(globals())
