"""Tests for core/runner.py and core/worker.py (features/17_dataset_preprocessing, todo E).

Ten made-up rows in three shards of 4, 4 and 2 rows (``testing_support.MADE_UP_ROWS``):

    shard 0: (1,1) (1,2) (1,3) (1,4)      shard 1: (1,5) (1,6) (2,1) (2,2)      shard 2: (2,3) (2,4)

Source lengths are 5, 3, 8, 8, 2, 9, 4, 8, 1, 7, so the filter ``lengths/short`` (at most 5) keeps
(1,1) (1,2) (1,5) (2,1) (2,3). Run standalone inside the CPU environment (it also runs under pytest):
    python dataset_preprocessing/core/test_runner.py
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset_preprocessing.core import filtering, rows, runner, store, worker  # noqa: E402
from dataset_preprocessing.core.runner import Flags, RunnerError, WorkUnit  # noqa: E402
from dataset_preprocessing.core.step import load_step  # noqa: E402
from dataset_preprocessing.core.store import DONE, MISSING, STALE  # noqa: E402
from dataset_preprocessing.core.testing_support import (  # noqa: E402
    MADE_UP_ROWS,
    expect_error,
    expected_fake_values,
    made_up_scored_pipeline,
    reload_with,
    run_tests,
    step_entry,
)

SHARD_ZERO = [(1, 1), (1, 2), (1, 3), (1, 4)]
GPU_SLURM = {"partition": "gpu", "gres": "gpu:a100:1", "time": "2:00:00", "mem_gb": 16, "cpus": 4}


def with_cpu_environment(installed=True):
    """Run a test with a made-up folder in place of ``core/``, in which the CPU environment is installed or not.

    The test gets the environment's folder as its argument. ``runner.CORE_DIR`` is put back
    afterwards. This keeps the tests independent of whether the real environment is installed.
    """

    def decorate(test):
        def wrapped():
            core_dir = tempfile.mkdtemp(prefix="core_")
            if installed:
                os.makedirs(os.path.join(core_dir, "env", "bin"))
                with open(os.path.join(core_dir, "env", "bin", "python"), "w", encoding="utf-8") as handle:
                    handle.write("")
            real_core_dir = runner.CORE_DIR
            runner.CORE_DIR = core_dir
            try:
                test(os.path.join(core_dir, "env"))
            finally:
                runner.CORE_DIR = real_core_dir

        wrapped.__name__ = test.__name__
        return wrapped

    return decorate


def units_of(pipeline, step_name, names):
    work_folder = store.WorkFolder(pipeline.work_folder)
    wanted = runner.input_row_keys(names, work_folder)
    return [
        (unit.shard, unit.state, unit.rows_in_input, unit.rows_pending)
        for unit in runner.step_units(work_folder, pipeline.step(step_name), wanted)
    ]


def fake_values(pipeline, step_name, row):
    """What the fake step must compute for a made-up row under the step's model, from the row id alone."""
    return expected_fake_values(row, pipeline.step(step_name).settings["model"])


def stored(pipeline, step_name, columns=("score", "source_characters")):
    """The stored values of a step for every row that has one: {(file_id, line): (score, source_characters)}."""
    table = store.load_table(pipeline, [f"{step_name}.{column}" for column in columns])
    present = table.present[f"{step_name}.{columns[0]}"]
    return {
        (int(file_id), int(line)): tuple(table.columns[f"{step_name}.{column}"][position] for column in columns)
        for position, (file_id, line) in enumerate(zip(table.file_id, table.line))
        if present[position]
    }


def run_all_tasks(pipeline, launch):
    """Run every task of a planned compute in this process; returns the summaries."""
    plan = runner.read_plan(launch.job_arguments[2])
    return [worker.run_task(plan, task) for task in range(launch.tasks)]


# ----------------------------------------------------------------------------------------------
# Pending units and the split over tasks
# ----------------------------------------------------------------------------------------------


def test_pending_units_for_an_input():
    # 'quality' has a value for all of shard 0, for one row of shard 1 and for one row of shard 2.
    pipeline = made_up_scored_pipeline(rows_with_quality=SHARD_ZERO + [(1, 5), (2, 3)])
    assert units_of(pipeline, "quality", ["all"]) == [(0, DONE, 4, 0), (1, DONE, 4, 3), (2, DONE, 2, 1)]
    # Of the five rows of lengths/short, only (2,1) in shard 1 has no value.
    filtering.run_filter(pipeline, "lengths", "short")
    assert units_of(pipeline, "quality", ["lengths/short"]) == [(0, DONE, 2, 0), (1, DONE, 2, 1), (2, DONE, 1, 0)]
    # Several row lists: the rows in every one of them.
    assert units_of(pipeline, "quality", ["all", "lengths/short"]) == units_of(pipeline, "quality", ["lengths/short"])

    plan = runner.plan_compute(pipeline, "quality", rows=["lengths/short"])
    assert [unit.shard for unit in plan.pending] == [1] and plan.rows_pending == 1 and plan.tasks == ((1,),)
    plan = runner.plan_compute(pipeline, "quality")  # the step's own input: all
    assert [(unit.shard, unit.rows_pending) for unit in plan.pending] == [(1, 3), (2, 1)]

    # A step that was never run: every shard is missing and every row pending.
    nothing = made_up_scored_pipeline(rows_with_quality=[])
    assert units_of(nothing, "quality", ["all"]) == [(0, MISSING, 4, 4), (1, MISSING, 4, 4), (2, MISSING, 2, 2)]
    # Every row has a value: nothing is pending.
    assert runner.plan_compute(made_up_scored_pipeline(), "quality").pending == ()


def test_refusals_before_anything_is_planned():
    pipeline = made_up_scored_pipeline(rows_with_quality=[])
    expect_error(RunnerError, lambda: runner.plan_compute(pipeline, "quality", rows=["lengths/short"]), "lengths/short", "does not exist yet")
    expect_error(Exception, lambda: runner.plan_compute(pipeline, "quality", rows=["lengths/no_such_filter"]), "names no row list")
    expect_error(Exception, lambda: runner.plan_compute(pipeline, "no_such_step"), "No step named")
    not_ingested = reload_with(pipeline, lambda raw: raw.update(name="another_name"))
    expect_error(RunnerError, lambda: runner.plan_compute(not_ingested, "quality"), "has not been ingested")
    expect_error(RunnerError, lambda: runner.pipeline_status(not_ingested), "has not been ingested")


def test_split_over_array_tasks():
    def units(*rows_pending):
        return [WorkUnit(shard, MISSING, 250, pending, False) for shard, pending in enumerate(rows_pending)]

    # Largest first, each to the task with the fewest rows so far (the lowest task on a tie):
    # 4 -> task 0, 4 -> task 1, 2 -> task 0 (4 = 4, lowest), 1 -> task 1 (4 < 6).
    assert runner.split_units(units(4, 4, 2, 1), 2) == [[0, 2], [1, 3]]
    # Three tasks: 4, 4, 2 open one task each; 1 joins the task with 2 rows.
    assert runner.split_units(units(4, 4, 2, 1), 3) == [[0], [1], [2, 3]]
    # More tasks than units: one unit each, no empty task.
    assert runner.split_units(units(4, 4, 2, 1), 9) == [[0], [1], [2], [3]]
    assert runner.split_units(units(4, 4, 2, 1), 1) == [[0, 1, 2, 3]]
    # Uneven top-up: 10 rows alone balance against 3 + 3 + 3.
    assert runner.split_units(units(3, 10, 3, 3), 2) == [[1], [0, 2, 3]]
    # Every unit is given out exactly once.
    shares = runner.split_units(units(*range(1, 12)), 4)
    assert sorted(shard for share in shares for shard in share) == list(range(11)) and len(shares) == 4


def test_limit_shards_takes_the_first_pending_shards():
    pipeline = made_up_scored_pipeline(rows_with_quality=SHARD_ZERO)  # shard 0 is done
    plan = runner.plan_compute(pipeline, "quality", limit_shards=1)
    assert [unit.shard for unit in plan.pending] == [1] and plan.tasks == ((1,),) and plan.rows_pending == 4
    plan = runner.plan_compute(pipeline, "quality", limit_shards=2, tasks=4)
    assert plan.tasks == ((1,), (2,))
    assert Flags.from_environment({"LIMIT_SHARDS": "1"}).limit_shards == 1
    assert Flags.from_environment({}).limit_shards is None
    expect_error(RunnerError, lambda: Flags.from_environment({"LIMIT_SHARDS": "first"}), "LIMIT_SHARDS")
    expect_error(RunnerError, lambda: Flags.from_environment({"LOCAL_WORKERS": "0"}), "LOCAL_WORKERS")
    flags = Flags.from_environment({"DRYRUN": "1", "LOCAL": "0", "LOCAL_WORKERS": "3"})
    assert flags == Flags(dry_run=True, local=False, local_workers=3, limit_shards=None)


# ----------------------------------------------------------------------------------------------
# The sbatch command
# ----------------------------------------------------------------------------------------------


@with_cpu_environment()
def test_dry_run_sbatch_command(environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=[], quality_step={"slurm": dict(GPU_SLURM), "array_tasks": 2})
    work_folder = store.WorkFolder(pipeline.work_folder)
    logs = work_folder.logs_dir("quality")

    launch = runner.launch_compute(pipeline, "quality", Flags(dry_run=True))
    assert launch.mode == runner.ARRAY and launch.tasks == 2
    output = launch.sbatch_arguments[-1]
    assert launch.sbatch_arguments[:-1] == [
        "--array=0-1", "--partition=gpu", "--gres=gpu:a100:1", "--time=2:00:00", "--mem=16G", "--cpus-per-task=4",
        "--requeue", "--open-mode=append", "--job-name=compute-quality",
    ]
    assert output.startswith(f"--output={logs}/compute-") and output.endswith("-task%a.log")
    environment, module, plan_path = launch.job_arguments
    assert environment == environments  # the CPU environment: fake_score has none of its own
    assert module == "worker" and plan_path.startswith(f"{logs}/compute-") and plan_path.endswith(".json")
    # A dry run writes nothing.
    assert not os.path.exists(logs) and not os.path.exists(work_folder.pipeline_yaml)

    # --gres replaces the GPU type for one launch; the yaml's own type is untouched.
    launch = runner.launch_compute(pipeline, "quality", Flags(dry_run=True), gres="gpu:l40s:1")
    assert "--gres=gpu:l40s:1" in launch.sbatch_arguments and "--gres=gpu:a100:1" not in launch.sbatch_arguments
    assert pipeline.step("quality").slurm.gres == "gpu:a100:1"
    expect_error(RunnerError, lambda: runner.launch_compute(pipeline, "lengths", Flags(dry_run=True), gres="gpu:l40s:1"), "CPU step")
    expect_error(RunnerError, lambda: runner.launch_compute(pipeline, "quality", Flags(dry_run=True), gres="l40s"), "gpu:l40s:1")

    # LIMIT_SHARDS=1: one task, one shard.
    launch = runner.launch_compute(pipeline, "quality", Flags(dry_run=True, limit_shards=1))
    assert launch.sbatch_arguments[0] == "--array=0-0" and launch.tasks == 1

    # A CPU step has no --gres; a single job uses the single-job resources.
    cpu_step = made_up_scored_pipeline(rows_with_quality=[])
    launch = runner.launch_compute(cpu_step, "quality", Flags(dry_run=True))
    assert launch.sbatch_arguments[:2] == ["--array=0-0", "--partition=cpu"] and launch.job_arguments[1] == "worker"
    assert not any(argument.startswith("--gres") for argument in launch.sbatch_arguments)
    launch = runner.launch_filter(cpu_step, "lengths", "short", Flags(dry_run=True))
    assert launch.mode == runner.SINGLE
    assert launch.sbatch_arguments[:-1] == [
        "--partition=cpu", "--time=1:00:00", "--mem=4G", "--cpus-per-task=1", "--requeue", "--open-mode=append",
        "--job-name=filter-short",
    ]
    assert launch.job_arguments == [environments, "filtering", cpu_step.path, "lengths", "short"]
    # The report job of the pipeline: a single job, on all rows or on a row list.
    launch = runner.launch_report(cpu_step, Flags(dry_run=True))
    assert launch.mode == runner.SINGLE and launch.job_arguments == [environments, "report", cpu_step.path]
    assert "--job-name=report" in launch.sbatch_arguments and launch.sbatch_arguments[-1].startswith(f"--output={cpu_step.work_folder}/logs/report-")
    launch = runner.launch_report(cpu_step, Flags(dry_run=True), rows=["all"])
    assert launch.job_arguments[1:] == ["report", cpu_step.path, "--rows", "all"]
    expect_error(RunnerError, lambda: runner.launch_report(cpu_step, Flags(dry_run=True), rows=["lengths/short"]), "does not exist yet")


@with_cpu_environment()
def test_jobs_are_told_when_they_address_the_sample(_environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=[])
    block = {"fraction": 0.5, "minimum_rows_per_corpus": 1, "seed": 1, "shard_size": 2}
    sample = reload_with(pipeline, lambda raw: raw.update(sample=block), sample=True)
    full = reload_with(pipeline, lambda raw: raw.update(sample=block, name="not_ingested_yet"))
    assert runner.launch_ingest(sample, Flags(dry_run=True)).job_arguments[1:] == ["ingest", sample.path, "--sample"]
    assert runner.launch_ingest(full, Flags(dry_run=True)).job_arguments[1:] == ["ingest", full.path]
    assert sample.name == "made_up_sample"
    # An ingest that is already there is refused before a job is submitted.
    expect_error(Exception, lambda: runner.launch_ingest(pipeline, Flags(dry_run=True)), "already ingested")


def test_launch_names_do_not_collide():
    folder = tempfile.mkdtemp(prefix="logs_")
    first = runner.new_launch_name(folder, "compute")
    assert first.startswith("compute-") and runner.new_launch_name(folder, "compute") == first  # nothing was written yet
    for left_behind in (f"{first}.json", f"{first}-task0.log"):
        with open(os.path.join(folder, left_behind), "w", encoding="utf-8") as handle:
            handle.write("")
        second = runner.new_launch_name(folder, "compute")
        if second.startswith(first):  # still the same second: a number is added
            assert second == f"{first}-2"
        os.remove(os.path.join(folder, left_behind))
    with open(os.path.join(folder, f"{first}.json"), "w", encoding="utf-8") as handle:
        handle.write("")
    with open(os.path.join(folder, f"{first}-2.json"), "w", encoding="utf-8") as handle:
        handle.write("")
    third = runner.new_launch_name(folder, "compute")
    assert third not in (first, f"{first}-2")


def test_bash_output_survives_spaces_and_quotes():
    launch = runner.Launch(
        mode=runner.ARRAY,
        sbatch_arguments=["--array=0-1", "--output=/made up/folder/it's-task%a.log"],
        job_arguments=["/made up/environment", "worker", "/made up/plan $HOME.json"],
        tasks=2,
        local_logs=["/made up/a.log", "/made up/b.log"],
    )
    script = launch.as_bash() + '\nprintf "%s\\n" "$MODE" "$TASKS" "${SBATCH_ARGS[@]}" "${JOB_ARGS[@]}" "${LOCAL_LOGS[@]}"\n'
    printed = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.splitlines()
    assert printed == ["array", "2"] + launch.sbatch_arguments + launch.job_arguments + launch.local_logs


@with_cpu_environment(installed=False)
def test_environment_must_be_installed(_environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=[])
    expect_error(RunnerError, lambda: runner.launch_compute(pipeline, "quality", Flags()), "'cpu' is not installed", "install.sh cpu")
    assert not os.path.exists(store.WorkFolder(pipeline.work_folder).logs_dir("quality"))  # refused before the plan is written
    assert runner.launch_compute(pipeline, "quality", Flags(dry_run=True)).mode == runner.ARRAY  # a dry run only warns
    # An environment sits in the env/ folder next to its definition: core/ for the CPU one, the step's folder otherwise.
    package = os.path.dirname(os.path.dirname(os.path.abspath(runner.__file__)))
    assert runner.environment_folder("cpu") == os.path.join(runner.CORE_DIR, "env")
    assert runner.environment_folder("comet_quality") == os.path.join(package, "steps", "comet_quality", "env")
    assert runner.environment_folder("comet_quality", "/made/up/steps") == "/made/up/steps/comet_quality/env"


def test_the_cpu_environment_is_looked_for_in_core():
    package = os.path.dirname(os.path.dirname(os.path.abspath(runner.__file__)))
    assert runner.CORE_DIR == os.path.join(package, "core")
    assert runner.environment_folder("cpu") == os.path.join(package, "core", "env")


# ----------------------------------------------------------------------------------------------
# The worker: values are computed once, for the right rows
# ----------------------------------------------------------------------------------------------


@with_cpu_environment()
def test_worker_computes_only_rows_without_a_value(_environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=SHARD_ZERO + [(1, 5), (2, 3)])
    before = stored(pipeline, "quality")
    assert sorted(before) == SHARD_ZERO + [(1, 5), (2, 3)]
    step = load_step(pipeline.step("quality"), pipeline)

    launch = runner.launch_compute(pipeline, "quality", Flags(local=True, local_workers=2))
    assert launch.tasks == 2 and len(launch.local_logs) == 2
    plan = runner.read_plan(launch.job_arguments[2])
    assert plan["tasks"] == [[1], [2]] and plan["rows"] == ["all"] and plan["rows_pending"] == 4
    assert plan["fingerprint"] == pipeline.step("quality").fingerprint and plan["sample"] is False
    work_folder = store.WorkFolder(pipeline.work_folder)
    assert os.path.isfile(work_folder.pipeline_yaml) and os.path.isfile(work_folder.git_rev)

    summaries = run_all_tasks(pipeline, launch)
    assert [(summary.shards_computed, summary.rows_computed, summary.shards_failed) for summary in summaries] == [(1, 3, 0), (1, 1, 0)]
    assert sorted(step.compute_calls()) == [(1, 3), (2, 1)]  # (shard, rows): only the rows without a value

    after = stored(pipeline, "quality")
    assert sorted(after) == MADE_UP_ROWS
    for row in MADE_UP_ROWS:
        if row in before:  # a value that was there is not touched
            assert after[row] == before[row], row
        else:  # a new value belongs to the row's own text
            assert after[row] == fake_values(pipeline, "quality", row), row
    marker = store.read_marker(work_folder, "quality", 1)
    assert marker["rows_with_value"] == 4 and marker["rows_computed"] == 3

    # Running the same plan again (a requeued task) computes nothing; a new launch has nothing to do.
    again = run_all_tasks(pipeline, launch)
    assert [(summary.shards_computed, summary.shards_skipped) for summary in again] == [(0, 1), (0, 1)]
    assert sorted(step.compute_calls()) == [(1, 3), (2, 1)]
    assert runner.launch_compute(pipeline, "quality", Flags(local=True)).mode == runner.NOTHING


@with_cpu_environment()
def test_larger_input_computes_only_the_new_rows(_environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=[])
    filtering.run_filter(pipeline, "lengths", "short")
    step = load_step(pipeline.step("quality"), pipeline)
    short = [(1, 1), (1, 2), (1, 5), (2, 1), (2, 3)]

    run_all_tasks(pipeline, runner.launch_compute(pipeline, "quality", Flags(local=True), rows=["lengths/short"]))
    assert sorted(stored(pipeline, "quality")) == short
    assert sorted(step.compute_calls()) == [(0, 2), (1, 2), (2, 1)]

    run_all_tasks(pipeline, runner.launch_compute(pipeline, "quality", Flags(local=True)))  # the step's input: all
    assert sorted(step.compute_calls()) == [(0, 2), (0, 2), (1, 2), (1, 2), (2, 1), (2, 1)]  # 5 + 5 rows: each row once
    values = stored(pipeline, "quality")
    assert {row: values[row] for row in MADE_UP_ROWS} == {row: fake_values(pipeline, "quality", row) for row in MADE_UP_ROWS}
    # The merged files hold the rows in the shard's order.
    assert store.read_columns(store.WorkFolder(pipeline.work_folder), "quality", 1).keys.tolist() == rows.row_keys(
        [1, 1, 2, 2], [5, 6, 1, 2]
    ).tolist()


@with_cpu_environment()
def test_stale_step_is_refused_then_recomputed(_environments):
    pipeline = made_up_scored_pipeline()  # every row has a value, made by the model 'made-up-model'
    changed = reload_with(pipeline, lambda raw: step_entry(raw, "quality").update(model="another-made-up-model"))
    assert changed.step("quality").fingerprint != pipeline.step("quality").fingerprint
    assert units_of(changed, "quality", ["all"]) == [(0, STALE, 4, 4), (1, STALE, 4, 4), (2, STALE, 2, 2)]
    expect_error(RunnerError, lambda: runner.launch_compute(changed, "quality", Flags(local=True)), "3 shard(s)", "--rerun-stale")
    assert not os.path.exists(store.WorkFolder(changed.work_folder).logs_dir("quality"))
    # A setting that is not part of the fingerprint changes nothing.
    same = reload_with(pipeline, lambda raw: step_entry(raw, "quality").update(batch_size=64))
    assert runner.plan_compute(same, "quality").pending == ()

    # A plan made before the yaml changed is refused by the worker.
    old_pipeline = made_up_scored_pipeline(rows_with_quality=[])
    old_launch = runner.launch_compute(old_pipeline, "quality", Flags(local=True))
    newer = reload_with(old_pipeline, lambda raw: step_entry(raw, "quality").update(model="another-made-up-model"))
    plan = runner.read_plan(old_launch.job_arguments[2])
    expect_error(worker.WorkerError, lambda: worker.run_task(plan, 0, pipeline=newer), "changed since this launch")
    expect_error(worker.WorkerError, lambda: worker.run_task(plan, 5), "no task 5")

    # A shard that turns stale after the launch was planned (without --rerun-stale) is not overwritten: it fails.
    work_folder = store.WorkFolder(old_pipeline.work_folder)
    keys = work_folder.read_shard_rows(0)
    stale_columns = {
        "score": np.zeros(keys.size, dtype=np.float32),
        "source_characters": np.zeros(keys.size, dtype=np.int32),
        "longer_side": np.array(["equal"] * keys.size, dtype=object),
        "source_is_empty": np.zeros(keys.size, dtype=bool),
    }
    store.write_columns(work_folder, "quality", 0, keys, stale_columns, "another-fingerprint", seconds=0.0)
    summary = worker.run_task(plan, 0)
    assert (summary.shards_computed, summary.shards_failed) == (2, 1)
    assert store.read_failure(work_folder, "quality", 0)["error"] == "StoreError"
    assert store.read_marker(work_folder, "quality", 0)["fingerprint"] == "another-fingerprint"

    launch = runner.launch_compute(changed, "quality", Flags(local=True, local_workers=3), rerun_stale=True)
    assert runner.read_plan(launch.job_arguments[2])["rerun_stale"] is True
    run_all_tasks(changed, launch)
    values = stored(changed, "quality")
    assert {row: values[row] for row in MADE_UP_ROWS} == {row: fake_values(changed, "quality", row) for row in MADE_UP_ROWS}
    assert fake_values(changed, "quality", (1, 1)) != fake_values(pipeline, "quality", (1, 1))  # the model is part of the score
    assert units_of(changed, "quality", ["all"]) == [(0, DONE, 4, 0), (1, DONE, 4, 0), (2, DONE, 2, 0)]


@with_cpu_environment()
def test_failed_shard_is_marked_and_the_others_go_on(_environments):
    pipeline = made_up_scored_pipeline(rows_with_quality=[])
    work_folder = store.WorkFolder(pipeline.work_folder)
    step = load_step(pipeline.step("quality"), pipeline)
    os.environ["FAKE_SCORE_FAIL_SHARDS"] = "1"
    try:
        launch = runner.launch_compute(pipeline, "quality", Flags(local=True))
        (summary,) = run_all_tasks(pipeline, launch)
    finally:
        del os.environ["FAKE_SCORE_FAIL_SHARDS"]
    assert (summary.shards_computed, summary.shards_failed, summary.rows_computed) == (2, 1, 6)
    failure = store.read_failure(work_folder, "quality", 1)
    assert failure["error"] == "RuntimeError" and "made-up failure" in failure["message"]
    assert store.read_marker(work_folder, "quality", 1) is None and store.read_failure(work_folder, "quality", 0) is None
    status = runner.pipeline_status(pipeline).steps[1]
    assert (status.shards_done, status.shards_failed, status.shards_pending, status.shards_stale) == (2, 1, 0, 0)
    assert status.failures == ((1, "RuntimeError: a made-up failure of shard 1"),)
    assert "failed: shard 1: RuntimeError" in runner.format_status(runner.pipeline_status(pipeline))

    # The next launch holds only the failed shard; once it is written the failure marker is gone.
    launch = runner.launch_compute(pipeline, "quality", Flags(local=True))
    assert runner.read_plan(launch.job_arguments[2])["tasks"] == [[1]]
    run_all_tasks(pipeline, launch)
    assert store.read_failure(work_folder, "quality", 1) is None
    assert sorted(step.compute_calls()) == [(0, 4), (1, 4), (2, 2)]
    status = runner.pipeline_status(pipeline).steps[1]
    assert (status.shards_done, status.shards_failed, status.shards_pending) == (3, 0, 0)


def test_wait_for_gpu_tries_again_then_gives_up():
    def probe_that_works_on_try(number):
        calls = []

        def probe():
            calls.append(1)
            return len(calls) >= number, "CUDA-capable device(s) is/are busy or unavailable"

        return probe

    pauses = []
    assert worker.wait_for_gpu(probe_that_works_on_try(1), sleep=pauses.append) == 1 and pauses == []  # usable at once
    assert worker.wait_for_gpu(probe_that_works_on_try(3), sleep=pauses.append) == 3 and pauses == [30, 30]
    assert worker.wait_for_gpu(probe_that_works_on_try(6), sleep=lambda seconds: None) == 6  # the last try still counts
    pauses = []
    expect_error(
        worker.WorkerError, lambda: worker.wait_for_gpu(probe_that_works_on_try(7), sleep=pauses.append),
        "still not usable after 6 tries", "busy or unavailable",
    )
    assert pauses == [30] * 5  # six tries, five pauses between them


@with_cpu_environment()
def test_a_task_waits_for_its_gpu_when_the_launch_asked_for_one(_environments):
    on_gpu = made_up_scored_pipeline(rows_with_quality=[], quality_step={"slurm": dict(GPU_SLURM)})
    step = load_step(on_gpu.step("quality"), on_gpu)
    launch = runner.launch_compute(on_gpu, "quality", Flags(local=True), gres="gpu:l40s:1")
    gpu_plan = runner.read_plan(launch.job_arguments[2])
    assert gpu_plan["slurm"]["gres"] == "gpu:l40s:1"  # the plan holds what this launch asked Slurm for
    on_cpu = made_up_scored_pipeline(rows_with_quality=[])
    cpu_plan = runner.read_plan(runner.launch_compute(on_cpu, "quality", Flags(local=True)).job_arguments[2])
    assert cpu_plan["slurm"]["gres"] is None

    # Under Slurm only, and only when the launch asked for a GPU.
    assert worker.needs_gpu_wait(gpu_plan, {"SLURM_JOB_ID": "123"})
    assert not worker.needs_gpu_wait(gpu_plan, {})
    assert not worker.needs_gpu_wait(cpu_plan, {"SLURM_JOB_ID": "123"})

    # The worker waits once, before the step computes anything.
    events = []
    real_wait, slurm_job = worker.wait_for_gpu, os.environ.get("SLURM_JOB_ID")
    worker.wait_for_gpu = lambda: events.append(("waited", len(step.compute_calls())))
    os.environ["SLURM_JOB_ID"] = "123"
    try:
        assert worker.run_task(gpu_plan, 0).shards_computed == 3 and events == [("waited", 0)]
        assert worker.run_task(cpu_plan, 0).shards_computed == 3 and events == [("waited", 0)]  # no GPU asked for: no wait
    finally:
        worker.wait_for_gpu = real_wait
        os.environ.pop("SLURM_JOB_ID", None)
        if slurm_job is not None:
            os.environ["SLURM_JOB_ID"] = slurm_job


# ----------------------------------------------------------------------------------------------
# status
# ----------------------------------------------------------------------------------------------


def test_status_counts_shards_rows_and_speed():
    pipeline = made_up_scored_pipeline(rows_with_quality=[], quality_step={"array_tasks": 2})
    work_folder = store.WorkFolder(pipeline.work_folder)
    fingerprint = pipeline.step("quality").fingerprint

    def write(shard, shard_rows, seconds):
        keys = rows.row_keys([row[0] for row in shard_rows], [row[1] for row in shard_rows])
        columns = {
            "score": np.ones(len(shard_rows), dtype=np.float32),
            "source_characters": np.ones(len(shard_rows), dtype=np.int32),
            "longer_side": np.array(["equal"] * len(shard_rows), dtype=object),
            "source_is_empty": np.zeros(len(shard_rows), dtype=bool),
        }
        store.write_columns(work_folder, "quality", shard, keys, columns, fingerprint, seconds=seconds)

    write(0, SHARD_ZERO, seconds=2.0)  # 4 rows in 2 seconds
    write(1, [(1, 5)], seconds=0.5)  # 1 row in half a second

    status = runner.pipeline_status(pipeline)
    assert (status.rows, status.shards, status.changed_raw_files) == (10, 3, ())
    lengths, quality = status.steps
    assert (lengths.shards_done, lengths.shards_pending, lengths.rows_computed, lengths.rows_asked) == (3, 0, 10, 10)
    # Shard 0 is done; shard 1 holds one of its four rows and shard 2 nothing: both are pending.
    assert (quality.shards_done, quality.shards_stale, quality.shards_failed, quality.shards_pending) == (1, 0, 0, 2)
    assert (quality.rows_computed, quality.rows_asked, quality.rows_with_value) == (5, 10, 5)
    # 5 rows in 2.5 seconds = 2 rows per second per task; 5 rows left with 2 tasks = 1.25 seconds.
    assert abs(quality.rows_per_second - 2.0) < 1e-9
    assert abs(quality.hours_left - 1.25 / 3600) < 1e-12
    text = runner.format_status(status)
    assert "shards: 1 done, 0 stale, 0 failed, 2 pending" in text and "5 of 10 input rows have a value (50.0%)" in text
    assert "2 rows per second per task" in text and "raw files: unchanged since the ingest" in text

    # Another checkpoint in the yaml: the two shards with a file are stale, shard 2 is still pending, no row counts.
    changed = reload_with(pipeline, lambda raw: step_entry(raw, "quality").update(precision="full"))
    quality = runner.pipeline_status(changed).steps[1]
    assert (quality.shards_done, quality.shards_stale, quality.shards_pending) == (0, 2, 1)
    assert (quality.rows_computed, quality.rows_asked, quality.rows_with_value) == (0, 10, 0)
    assert quality.rows_per_second is None and quality.hours_left is None

    # A step whose input is a filter that was not run yet: the rows cannot be counted, the shards with values can.
    waiting = reload_with(pipeline, lambda raw: step_entry(raw, "quality").update(input="lengths/short"))
    quality = runner.pipeline_status(waiting).steps[1]
    assert quality.rows_asked is None and "lengths/short" in quality.input_problem and quality.rows_with_value == 5
    assert "the input is not known yet" in runner.format_status(runner.pipeline_status(waiting))
    # Once that filter ran: of its five rows, (1,1) (1,2) (1,5) have a value; (2,1) and (2,3) do not.
    filtering.run_filter(waiting, "lengths", "short")
    quality = runner.pipeline_status(waiting).steps[1]
    assert (quality.rows_computed, quality.rows_asked, quality.rows_with_value) == (3, 5, 5)
    assert (quality.shards_done, quality.shards_pending) == (1, 2)
    assert "5 rows have a value in all" in runner.format_status(runner.pipeline_status(waiting))


def test_status_of_filters_and_raw_files():
    filters = {"upper": {"input": "lengths/short", "keep": [{"column": "score", "at_least": 3}]}}
    pipeline = made_up_scored_pipeline(filters)

    def filter_states(config):
        return {
            f"{step.name}/{one_filter.name}": (one_filter.state, one_filter.rows_in, one_filter.rows_kept)
            for step in runner.pipeline_status(config).steps
            for one_filter in step.filters
        }

    assert filter_states(pipeline) == {"lengths/short": ("not run", None, None), "quality/upper": ("not run", None, None)}
    filtering.run_filter(pipeline, "lengths", "short")
    filtering.run_filter(pipeline, "quality", "upper")
    # lengths/short keeps the rows with scores 1, 2, 5, 7, 9; of those, 5, 7 and 9 are at least 3.
    assert filter_states(pipeline) == {"lengths/short": ("up to date", 10, 5), "quality/upper": ("up to date", 5, 3)}

    # The yaml's threshold of lengths/short changes: that filter is out of date until it is run again ...
    tighter = reload_with(pipeline, lambda raw: step_entry(raw, "lengths")["filters"]["short"]["keep"][0].update(at_most=4))
    states = filter_states(tighter)
    assert states["lengths/short"][0] == "out of date" and states["quality/upper"][0] == "up to date"
    assert "its parameters in the pipeline yaml changed" in runner.format_status(runner.pipeline_status(tighter))
    # ... and once it is, the filter that reads its row list is out of date instead.
    filtering.run_filter(tighter, "lengths", "short")
    assert filter_states(tighter) == {"lengths/short": ("up to date", 10, 4), "quality/upper": ("out of date", 5, 3)}
    assert "its input 'lengths/short' changed after it ran" in runner.format_status(runner.pipeline_status(tighter))
    filtering.run_filter(tighter, "quality", "upper")
    assert filter_states(tighter)["quality/upper"] == ("up to date", 4, 3)  # lengths 3, 2, 4, 1 have the scores 2, 5, 7, 9 -> 5, 7 and 9

    # The input named in the yaml changes, or the checkpoint of the step whose column the filter read.
    other_input = reload_with(tighter, lambda raw: step_entry(raw, "quality")["filters"]["upper"].update(input="all"))
    assert filter_states(other_input)["quality/upper"][0] == "out of date"
    other_model = reload_with(tighter, lambda raw: step_entry(raw, "quality").update(model="another-made-up-model"))
    status = runner.pipeline_status(other_model)
    assert filter_states(other_model)["quality/upper"][0] == "out of date"
    assert "the checkpoint or precision of step 'quality'" in runner.format_status(status)

    # A raw file touched after the ingest is reported.
    assert runner.pipeline_status(pipeline).changed_raw_files == ()
    touched = os.path.join(pipeline.raw_dir, "beta.zho")
    os.utime(touched, (1_000_000_000, 1_000_000_000))
    status = runner.pipeline_status(pipeline)
    assert len(status.changed_raw_files) == 1 and status.changed_raw_files[0].startswith("beta.zho:")
    assert "WARNING: raw files changed since the ingest" in runner.format_status(status)


if __name__ == "__main__":
    run_tests(globals())
