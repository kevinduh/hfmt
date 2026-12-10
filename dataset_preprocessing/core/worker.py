"""One task of a compute launch (features/17_dataset_preprocessing, plan §5).

Started by ``dataset_preprocessing/job.sh`` inside the step's environment, as one task of an sbatch
array or with ``LOCAL=1``:

    python -m dataset_preprocessing.core.worker <plan file> [--task <n>]

The plan file (``steps/<step>/logs/compute-<launch>.json``, written by ``core/runner.py``) lists the
shards of every task. The task number is ``--task``, else ``SLURM_ARRAY_TASK_ID``, else 0. For each
of its shards the worker

    1. finds the input rows that have no value (again, at run time: a requeued or repeated task
       skips what is done),
    2. reads the text of those rows and calls the step's ``compute``,
    3. merges the new values into the shard's column file and writes the marker.

A task whose launch asked Slurm for a GPU (the step's ``slurm.gres`` in the pipeline yaml, or
``--gres``; it is in the plan) first waits until that GPU is usable. GPUs in exclusive-process mode make tasks that start at the same moment
race for GPUs, and a loser fails with "CUDA-capable device(s) is/are busy or unavailable"; Slurm
does not retry a task that failed on its own. ``egs/job.sh`` waits for the same reason.

A shard that fails gets a ``.failed.json`` marker and the traceback goes to the log; the task goes on
with its next shard and exits with an error at the end. The log holds counts and times, never text.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.config import DEFAULT_STEPS_DIR, ConfigError, PipelineConfig, load_pipeline
from dataset_preprocessing.core.runner import RunnerError, input_row_keys, read_plan, rows_to_compute
from dataset_preprocessing.core.step import ShardRows, Step, StepError, load_step
from dataset_preprocessing.core.store import STALE, StoreError, WorkFolder, clear_failure, write_columns, write_failure


class WorkerError(Exception):
    """A task that cannot start: no such task in the plan, or a pipeline yaml that changed since the launch."""


@dataclass(frozen=True)
class TaskSummary:
    """What one task did. Counts only."""

    shards: int
    shards_computed: int
    shards_skipped: int  # nothing left to compute in them
    shards_failed: int
    rows_computed: int
    seconds: float


def log(message: str) -> None:
    print(message, flush=True)


GPU_TRIES = 6
GPU_PAUSE_SECONDS = 30


def gpu_is_usable() -> Tuple[bool, str]:
    """Try to put a tensor on the GPU, in a process of its own: a failed start of CUDA stays with a process."""
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; torch.zeros(1, device='cuda')"], capture_output=True, text=True
    )
    return probe.returncode == 0, probe.stderr.strip()


def needs_gpu_wait(plan: Mapping, environment: Optional[Mapping[str, str]] = None) -> bool:
    """Whether a task waits for its GPU first: its launch asked Slurm for one, and it runs under Slurm."""
    environment = os.environ if environment is None else environment
    return bool(plan["slurm"].get("gres")) and bool(environment.get("SLURM_JOB_ID"))


def wait_for_gpu(
    probe: Callable[[], Tuple[bool, str]] = gpu_is_usable,
    tries: int = GPU_TRIES,
    pause_seconds: float = GPU_PAUSE_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Wait until the GPU is usable; returns the number of tries it took. Gives up after ``tries``."""
    for attempt in range(1, tries + 1):
        usable, error = probe()
        if usable:
            return attempt
        if attempt == tries:
            raise WorkerError(f"The GPU is still not usable after {tries} tries: {error}")
        log(f"worker: GPU not usable (try {attempt}); trying again in {pause_seconds:g} s")
        sleep(pause_seconds)
    raise WorkerError("wait_for_gpu needs at least one try.")


def compute_shard(step: Step, work_folder: WorkFolder, shard: int, wanted, rerun_stale: bool) -> int:
    """Give every input row of one shard a value. Returns how many rows were computed (0: none were missing)."""
    name, fingerprint = step.name, step.config.fingerprint
    shard_keys, _, pending, state = rows_to_compute(work_folder, name, fingerprint, shard, wanted)
    if state == STALE and not rerun_stale:
        raise StoreError(
            f"Shard {shard} of step '{name}' was made by another checkpoint or precision. "
            "Launch the step again with --rerun-stale to recompute it."
        )
    if not pending.any():
        return 0
    started = time.monotonic()
    source = work_folder.read_shard_text(shard, step.pipeline.source_language)
    target = work_folder.read_shard_text(shard, step.pipeline.target_language)
    if len(source) != shard_keys.size or len(target) != shard_keys.size:
        raise StoreError(
            f"Shard {shard}: {shard_keys.size} rows, but {len(source)} source and {len(target)} target lines of text."
        )
    positions = pending.nonzero()[0]
    rows = ShardRows(
        shard=shard,
        keys=shard_keys[positions],
        source=[source[position] for position in positions],
        target=[target[position] for position in positions],
    )
    columns = step.checked_columns(rows, step.compute(rows))
    write_columns(
        work_folder, name, shard, rows.keys, columns, fingerprint,
        seconds=time.monotonic() - started, replace=state == STALE,
    )
    return len(rows)


def run_task(
    plan: dict,
    task: int,
    pipeline: Optional[PipelineConfig] = None,
    steps_dir: str = DEFAULT_STEPS_DIR,
) -> TaskSummary:
    """Run the shards of one task of a plan. ``pipeline``: an already loaded config (tests)."""
    if not 0 <= task < len(plan["tasks"]):
        raise WorkerError(f"The plan has {len(plan['tasks'])} task(s); there is no task {task}.")
    if pipeline is None:
        pipeline = load_pipeline(plan["pipeline_yaml"], sample=bool(plan["sample"]), steps_dir=steps_dir)
    step_config = pipeline.step(plan["step"])
    if step_config.fingerprint != plan["fingerprint"]:
        raise WorkerError(
            f"Step '{step_config.name}': its checkpoint or precision in {plan['pipeline_yaml']} changed since this "
            "launch was planned. Launch it again."
        )
    if needs_gpu_wait(plan):
        wait_for_gpu()  # before anything is loaded or written
    work_folder = WorkFolder(pipeline.work_folder)
    step = load_step(step_config, pipeline, steps_dir)
    wanted = input_row_keys(plan["rows"], work_folder)
    shards: List[int] = list(plan["tasks"][task])
    log(f"worker: step '{step.name}' of pipeline '{pipeline.name}', task {task}: {len(shards)} shard(s)")

    started = time.monotonic()
    computed = skipped = failed = rows_computed = 0
    for shard in shards:
        shard_started = time.monotonic()
        try:
            rows_of_shard = compute_shard(step, work_folder, shard, wanted, bool(plan["rerun_stale"]))
        except Exception as error:  # noqa: BLE001 - one bad shard must not stop the others of the task
            failed += 1
            write_failure(work_folder, step.name, shard, error)
            log(f"worker: shard {shard} FAILED: {type(error).__name__}")
            traceback.print_exc()
            sys.stderr.flush()
            continue
        clear_failure(work_folder, step.name, shard)
        if rows_of_shard:
            computed += 1
            rows_computed += rows_of_shard
            seconds = time.monotonic() - shard_started
            log(f"worker: shard {shard}: {rows_of_shard:,} rows in {seconds:.1f} s ({rows_of_shard / max(seconds, 1e-9):,.0f} rows per second)")
        else:
            skipped += 1
            log(f"worker: shard {shard}: every input row has a value already")
    summary = TaskSummary(len(shards), computed, skipped, failed, rows_computed, time.monotonic() - started)
    log(
        f"worker: task {task} finished: {computed} shard(s) computed, {skipped} skipped, {failed} failed; "
        f"{rows_computed:,} rows in {summary.seconds:.1f} s"
    )
    return summary


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """``python -m dataset_preprocessing.core.worker <plan file> [--task <n>]``."""
    parser = argparse.ArgumentParser(prog="python -m dataset_preprocessing.core.worker")
    parser.add_argument("plan_file")
    parser.add_argument("--task", type=int, default=None, help="default: SLURM_ARRAY_TASK_ID, else 0")
    options = parser.parse_args(arguments)
    task = options.task if options.task is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID") or 0)
    try:
        summary = run_task(read_plan(options.plan_file), task)
    except (ConfigError, RunnerError, WorkerError, StoreError, StepError, rows_module.RowListError) as error:
        print(f"worker: {error}", file=sys.stderr)
        return 1
    return 1 if summary.shards_failed else 0


if __name__ == "__main__":
    sys.exit(main())
