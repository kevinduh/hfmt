"""Planning a launch and reporting status.

``dataset_preprocessing/launch.sh`` calls this module on the login node, in the CPU environment:

    python -m dataset_preprocessing.core.runner <ingest|compute|filter|report|export|status> <pipeline yaml> [...]

It checks the request against the pipeline yaml and the work folder, so a mistake fails before
anything is submitted. Human-readable lines go to stderr. For every command but ``status``, stdout is
bash that ``launch.sh`` evals:

    MODE=array                      array: one sbatch array (compute); single: one job; none: nothing to do
    SBATCH_ARGS=(--array=0-3 --partition=gpu --gres=gpu:a100:1 ... --requeue --open-mode=append ...)
    JOB_ARGS=(<environment folder> <module> <its arguments>)               the arguments of job.sh
    TASKS=4                         array: the number of tasks
    LOCAL_LOGS=(<log of task 0> ...)   array: where LOCAL=1 writes each task's output

**compute** is pass 1 of one step. A work unit is one (step, shard); it is pending when an input row
of that shard has no value. The pending units are split over the array tasks and written to a plan
file, ``steps/<step>/logs/compute-<launch>.json``; each task runs ``core/worker.py`` on its share.
Resume is the same command: shards whose input rows all have a value are not in the next plan.

**status** prints, per step, the shards done, stale, failed and pending, the rows computed against
the rows asked for, rows per second and the projected hours left; per filter the rows kept and
whether it is up to date with its inputs; per export its rows and whether its row list is still
the one it was made from; and any raw file that changed since the ingest.

**export** writes the rows of one row list as training files (``core/export.py``). It is refused
while the row list's filter, or a filter before it in the chain of inputs, is not up to date.

The environment flags (``SAMPLE``, ``DRYRUN``, ``LIMIT_SHARDS``, ``LOCAL``, ``LOCAL_WORKERS``) are read
here. ``USAGE`` below is the summary of the commands, their options and the flags that a wrong
command line prints; README.md, "Running a pipeline", says how they are used.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import shlex
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dataset_preprocessing.core import export, filtering, ingest
from dataset_preprocessing.core import rows as rows_module
from dataset_preprocessing.core.atomic import atomic_write_json
from dataset_preprocessing.core.config import (
    ALL_ROWS,
    DEFAULT_STEPS_DIR,
    PACKAGE_DIR,
    PipelineConfig,
    PipelineError,
    SlurmConfig,
    StepConfig,
    check_row_list_name,
    git_revision,
    load_pipeline,
    save_resolved,
    step_folder,
)
from dataset_preprocessing.core.report import parse_row_list_names
from dataset_preprocessing.core.step import load_step
from dataset_preprocessing.core.store import (
    DONE,
    EXPORT_RECORD_NAME,
    STALE,
    StoreError,
    WorkFolder,
    read_failure,
    read_marker,
    rows_with_value,
    shard_state,
)

ARRAY, SINGLE, NOTHING = "array", "single", "none"
CPU_ENVIRONMENT = "cpu"
CORE_DIR = os.path.join(PACKAGE_DIR, "core")  # holds the CPU environment's definition and, once installed, its env/
COMMANDS = ("ingest", "compute", "filter", "report", "export", "status")


class RunnerError(PipelineError):
    """A launch that cannot be made: nothing ingested, stale shards, a missing environment or row list."""


def say(message: str = "") -> None:
    """Human-readable output: stderr, so stdout stays pure bash for launch.sh."""
    print(message, file=sys.stderr)


# ----------------------------------------------------------------------------------------------
# Work units: which rows of which shards have no value yet
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkUnit:
    """One (step, shard) as a run on some input rows sees it."""

    shard: int
    state: str  # store.DONE, STALE or MISSING: what the shard's column file is
    rows_in_input: int  # rows of the shard that are in the input row list
    rows_pending: int  # of those, the rows without a value under the step's current fingerprint
    failed: bool  # the last attempt at the shard failed


def input_row_keys(names: Sequence[str], work_folder: WorkFolder) -> Optional[np.ndarray]:
    """The rows of an input given as row-list names (the rows in every one). None means every row."""
    names = tuple(dict.fromkeys(names))
    if names == (ALL_ROWS,):
        return None
    return rows_module.resolve_row_list(names, work_folder)


def rows_to_compute(
    work_folder: WorkFolder, step_name: str, fingerprint: str, shard: int, wanted: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """For one shard: its row keys, which of them are input rows, which of those need a value, and the file state.

    A file made by another fingerprint (stale) holds no values, so every input row of it needs one.
    """
    shard_keys = work_folder.read_shard_rows(shard)
    in_input = np.ones(shard_keys.size, dtype=bool) if wanted is None else rows_module.contains(wanted, shard_keys)
    state = shard_state(work_folder, step_name, shard, fingerprint)
    pending = in_input.copy()
    if state == DONE:
        pending &= ~np.isin(shard_keys, rows_with_value(work_folder, step_name, shard, fingerprint))
    return shard_keys, in_input, pending, state


def step_units(work_folder: WorkFolder, step: StepConfig, wanted: Optional[np.ndarray]) -> List[WorkUnit]:
    """Every shard of the pipeline as a work unit of the step, for the given input rows."""
    units = []
    for shard in work_folder.shard_indices():
        _, in_input, pending, state = rows_to_compute(work_folder, step.name, step.fingerprint, shard, wanted)
        failed = read_failure(work_folder, step.name, shard) is not None
        units.append(WorkUnit(shard, state, int(in_input.sum()), int(pending.sum()), failed))
    return units


def select_pending(units: Sequence[WorkUnit], step_name: str, rerun_stale: bool, limit_shards: Optional[int]) -> List[WorkUnit]:
    """The units a run computes: those with a pending row, in shard order; the first ``limit_shards`` of them.

    A step with a stale shard is refused unless ``rerun_stale``: its values would come from two
    checkpoints or precisions. With it, the stale shards that hold input rows are recomputed.
    """
    stale = [unit.shard for unit in units if unit.state == STALE]
    if stale and not rerun_stale:
        raise RunnerError(
            f"Step '{step_name}': {len(stale)} shard(s) were made by another checkpoint or precision (stale). "
            "Add --rerun-stale to recompute them, or give the new checkpoint its own step name so that both "
            "columns exist."
        )
    pending = [unit for unit in units if unit.rows_pending > 0]
    return pending if limit_shards is None else pending[:limit_shards]


def split_units(units: Sequence[WorkUnit], tasks: int) -> List[List[int]]:
    """Share the units out over at most ``tasks`` array tasks: a list of shard lists, one per task.

    The units go out largest first, each to the task with the fewest rows so far, so a top-up run
    with uneven shards is still balanced. A task that got no unit is left out.
    """
    tasks = max(1, tasks)
    shares: List[List[int]] = [[] for _ in range(tasks)]
    rows_of = [0] * tasks
    for unit in sorted(units, key=lambda unit: (-unit.rows_pending, unit.shard)):
        task = min(range(tasks), key=lambda index: (rows_of[index], index))
        shares[task].append(unit.shard)
        rows_of[task] += unit.rows_pending
    return [sorted(share) for share in shares if share]


# ----------------------------------------------------------------------------------------------
# Environments and sbatch options
# ----------------------------------------------------------------------------------------------


def environment_folder(name: str, steps_dir: str = DEFAULT_STEPS_DIR) -> str:
    """Where ``install.sh <name>`` creates an environment: the ``env/`` folder next to its definition."""
    definition_dir = CORE_DIR if name == CPU_ENVIRONMENT else step_folder(name, steps_dir)
    return os.path.join(definition_dir, "env")


def check_environment(name: str, steps_dir: str = DEFAULT_STEPS_DIR) -> str:
    """The folder of an installed environment. Fails when it is not installed."""
    folder = environment_folder(name, steps_dir)
    if not os.path.isfile(os.path.join(folder, "bin", "python")):
        raise RunnerError(
            f"The environment '{name}' is not installed (no {folder}/bin/python). "
            f"Run: bash dataset_preprocessing/install.sh {name}"
        )
    return folder


def with_gres(slurm: SlurmConfig, gres: Optional[str], step_name: str) -> SlurmConfig:
    """The step's Slurm resources with ``--gres`` of this launch in place of its ``slurm.gres``."""
    if gres is None:
        return slurm
    if slurm.gres is None:
        raise RunnerError(f"--gres: step '{step_name}' has no slurm.gres in the pipeline yaml (it is a CPU step).")
    if not gres.startswith("gpu"):
        raise RunnerError(f"--gres: expected e.g. gpu:l40s:1, got '{gres}'.")
    return dataclasses.replace(slurm, gres=gres)


def sbatch_arguments(slurm: SlurmConfig, job_name: str, log: str, array_tasks: Optional[int] = None) -> List[str]:
    """The sbatch options of a launch. ``log`` is sbatch's --output pattern (%a = array index).

    --requeue reruns a task after a node failure or preemption (it then skips the shards that are
    done), and --open-mode=append keeps the earlier attempt's log.
    """
    arguments = [] if array_tasks is None else [f"--array=0-{array_tasks - 1}"]
    arguments.append(f"--partition={slurm.partition}")
    if slurm.gres:
        arguments.append(f"--gres={slurm.gres}")
    arguments += [
        f"--time={slurm.time}",
        f"--mem={slurm.mem_gb}G",
        f"--cpus-per-task={slurm.cpus}",
        "--requeue",
        "--open-mode=append",
        f"--job-name={job_name}",
        f"--output={log}",
    ]
    return arguments


@dataclass
class Launch:
    """What launch.sh is told to run."""

    mode: str  # ARRAY, SINGLE or NOTHING
    sbatch_arguments: List[str] = field(default_factory=list)
    job_arguments: List[str] = field(default_factory=list)  # of job.sh: environment folder, module, its arguments
    tasks: int = 1
    local_logs: List[str] = field(default_factory=list)

    def as_bash(self) -> str:
        """The assignments launch.sh evals."""

        def array(values: Sequence[str]) -> str:
            return "(" + " ".join(shlex.quote(value) for value in values) + ")"

        return "\n".join(
            [
                f"MODE={self.mode}",
                f"SBATCH_ARGS={array(self.sbatch_arguments)}",
                f"JOB_ARGS={array(self.job_arguments)}",
                f"TASKS={self.tasks}",
                f"LOCAL_LOGS={array(self.local_logs)}",
            ]
        )


@dataclass(frozen=True)
class Flags:
    """The environment flags of a launch."""

    dry_run: bool = False
    local: bool = False
    local_workers: int = 1
    limit_shards: Optional[int] = None

    @staticmethod
    def from_environment(environment: Optional[Dict[str, str]] = None) -> "Flags":
        environment = os.environ if environment is None else environment

        def switched_on(name: str) -> bool:
            return environment.get(name, "") not in ("", "0")

        def positive(name: str) -> Optional[int]:
            value = environment.get(name, "")
            if value == "":
                return None
            if not value.isdigit() or int(value) < 1:
                raise RunnerError(f"{name}: expected a whole number of 1 or more, got '{value}'.")
            return int(value)

        return Flags(
            dry_run=switched_on("DRYRUN"),
            local=switched_on("LOCAL"),
            local_workers=positive("LOCAL_WORKERS") or 1,
            limit_shards=positive("LIMIT_SHARDS"),
        )


def new_launch_name(folder: str, prefix: str) -> str:
    """``<prefix>-<date>-<time>``, with a number added if a launch of that second already left files there."""
    base = f"{prefix}-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    existing = os.listdir(folder) if os.path.isdir(folder) else []
    name, number = base, 1
    while any(entry.startswith((name + ".", name + "-task")) for entry in existing):
        number += 1
        name = f"{base}-{number}"
    return name


def require_ingest(pipeline: PipelineConfig) -> WorkFolder:
    """The pipeline's work folder. Fails unless its ingest finished."""
    work_folder = WorkFolder(pipeline.work_folder)
    if not os.path.isfile(work_folder.manifest):
        raise RunnerError(
            f"Pipeline '{pipeline.name}' has not been ingested (no {work_folder.manifest}). "
            "Run: bash dataset_preprocessing/launch.sh ingest <pipeline yaml>"
        )
    return work_folder


def check_row_lists_exist(names: Sequence[str], work_folder: WorkFolder, where: str) -> None:
    """Fail when a named row list has no file yet (its filter was not run)."""
    for name in names:
        path = rows_module.row_list_path(name, work_folder)
        if path is not None and not os.path.isfile(path):
            raise RunnerError(f"{where}: the row list '{name}' does not exist yet (no {path}). Run its filter first.")


def _pipeline_yaml(pipeline: PipelineConfig) -> str:
    if pipeline.path is None:
        raise RunnerError("The pipeline was not loaded from a yaml file, so a job could not load it again.")
    return pipeline.path


def _sample_arguments(pipeline: PipelineConfig) -> List[str]:
    """Jobs are told which pipeline they address on the command line, not through SAMPLE in their environment."""
    return ["--sample"] if pipeline.sample_active else []


# ----------------------------------------------------------------------------------------------
# compute: the plan of one launch
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputePlan:
    """What one launch of a step's pass 1 does."""

    step: StepConfig
    rows: Tuple[str, ...]  # the input: row-list names
    rerun_stale: bool
    slurm: SlurmConfig
    units: Tuple[WorkUnit, ...]  # every shard, as this input sees it
    pending: Tuple[WorkUnit, ...]  # the units this launch computes
    tasks: Tuple[Tuple[int, ...], ...]  # the shards of each array task
    limit_shards: Optional[int]

    @property
    def rows_pending(self) -> int:
        return sum(unit.rows_pending for unit in self.pending)

    def rows_of_task(self, task: int) -> int:
        rows_of_shard = {unit.shard: unit.rows_pending for unit in self.pending}
        return sum(rows_of_shard[shard] for shard in self.tasks[task])


def plan_compute(
    pipeline: PipelineConfig,
    step_name: str,
    rows: Optional[Sequence[str]] = None,
    gres: Optional[str] = None,
    rerun_stale: bool = False,
    limit_shards: Optional[int] = None,
    tasks: Optional[int] = None,
) -> ComputePlan:
    """Work out what a launch of ``compute <step>`` does. Writes nothing.

    ``rows``: row-list names in place of the step's ``input``. ``tasks``: the number of tasks in
    place of the step's ``array_tasks`` (``LOCAL_WORKERS``).
    """
    step = pipeline.step(step_name)
    names = step.input if rows is None else tuple(rows)
    for name in names:
        check_row_list_name(name, pipeline.steps, "--rows" if rows is not None else f"steps[{step_name}].input")
    work_folder = require_ingest(pipeline)
    check_row_lists_exist(names, work_folder, f"compute {step_name}")
    slurm = with_gres(step.slurm, gres, step_name)
    units = step_units(work_folder, step, input_row_keys(names, work_folder))
    pending = select_pending(units, step_name, rerun_stale, limit_shards)
    shares = split_units(pending, step.array_tasks if tasks is None else tasks) if pending else []
    return ComputePlan(
        step=step,
        rows=tuple(names),
        rerun_stale=rerun_stale,
        slurm=slurm,
        units=tuple(units),
        pending=tuple(pending),
        tasks=tuple(tuple(share) for share in shares),
        limit_shards=limit_shards,
    )


def plan_record(plan: ComputePlan, pipeline: PipelineConfig, launch_name: str) -> dict:
    """The plan file of a launch: what each task computes, and what the launch was made from."""
    return {
        "launch": launch_name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_rev": git_revision(),
        "pipeline_yaml": _pipeline_yaml(pipeline),
        "pipeline": pipeline.name,
        "sample": pipeline.sample_active,
        "step": plan.step.name,
        "type": plan.step.type,
        "settings": dict(plan.step.settings),
        "fingerprint": plan.step.fingerprint,
        "rows": list(plan.rows),
        "rerun_stale": plan.rerun_stale,
        "limit_shards": plan.limit_shards,
        "slurm": dataclasses.asdict(plan.slurm),
        "rows_pending": plan.rows_pending,
        "tasks": [list(share) for share in plan.tasks],
    }


def read_plan(path: str) -> dict:
    """A plan file written by a launch."""
    if not os.path.isfile(path):
        raise RunnerError(f"There is no plan file at {path}.")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def describe_plan(plan: ComputePlan, pipeline: PipelineConfig) -> List[str]:
    """The lines a compute launch prints: counts only."""
    rows_in_input = sum(unit.rows_in_input for unit in plan.units)
    rows_without_value = sum(unit.rows_pending for unit in plan.units)
    lines = [
        f"compute '{plan.step.name}' ({plan.step.type}) of pipeline '{pipeline.name}' on the rows: {', '.join(plan.rows)}",
        f"  input rows: {rows_in_input:,}    with a value: {rows_in_input - rows_without_value:,}    "
        f"to compute: {rows_without_value:,} in {sum(1 for unit in plan.units if unit.rows_pending)} shard(s)",
    ]
    stale = sum(1 for unit in plan.units if unit.state == STALE)
    if stale:
        lines.append(f"  --rerun-stale: {stale} stale shard(s); those that hold input rows are recomputed")
    if plan.limit_shards is not None:
        lines.append(f"  LIMIT_SHARDS={plan.limit_shards}: this launch computes {plan.rows_pending:,} rows in {len(plan.pending)} shard(s)")
    for task, share in enumerate(plan.tasks):
        lines.append(f"  task {task}: {len(share)} shard(s), {plan.rows_of_task(task):,} rows")
    return lines


def launch_compute(
    pipeline: PipelineConfig,
    step_name: str,
    flags: Flags,
    rows: Optional[Sequence[str]] = None,
    gres: Optional[str] = None,
    rerun_stale: bool = False,
    steps_dir: str = DEFAULT_STEPS_DIR,
) -> Launch:
    """Plan ``compute <step>``; unless it is a dry run, write the plan file and save the resolved config."""
    run_here = flags.local and not flags.dry_run
    plan = plan_compute(
        pipeline, step_name, rows=rows, gres=gres, rerun_stale=rerun_stale,
        limit_shards=flags.limit_shards, tasks=flags.local_workers if run_here else None,
    )
    for line in describe_plan(plan, pipeline):
        say(line)
    if not plan.pending:
        say("  Nothing to compute: every input row has a value.")
        return Launch(NOTHING)
    load_step(plan.step, pipeline, steps_dir).check_compute()
    environment = _environment_for_launch(plan.step.environment, steps_dir, flags)
    logs_dir = WorkFolder(pipeline.work_folder).logs_dir(step_name)
    launch_name = new_launch_name(logs_dir, "compute")
    plan_path = os.path.join(logs_dir, f"{launch_name}.json")
    if not flags.dry_run:
        atomic_write_json(plan_path, plan_record(plan, pipeline, launch_name))  # also creates the logs folder
        save_resolved(pipeline)
    say(f"  plan: {plan_path}" + ("   (dry run: not written)" if flags.dry_run else ""))
    say(f"  logs: {os.path.join(logs_dir, launch_name)}-task<n>.log")
    return Launch(
        mode=ARRAY,
        sbatch_arguments=sbatch_arguments(
            plan.slurm, f"compute-{step_name}", os.path.join(logs_dir, f"{launch_name}-task%a.log"), array_tasks=len(plan.tasks)
        ),
        job_arguments=[environment, "worker", plan_path],
        tasks=len(plan.tasks),
        local_logs=[os.path.join(logs_dir, f"{launch_name}-task{task}.log") for task in range(len(plan.tasks))],
    )


def _environment_for_launch(name: str, steps_dir: str, flags: Flags) -> str:
    """The environment folder of a launch. A dry run only warns when it is not installed."""
    try:
        return check_environment(name, steps_dir)
    except RunnerError as error:
        if not flags.dry_run:
            raise
        say(f"  WARNING: {error}")
        return environment_folder(name, steps_dir)


# ----------------------------------------------------------------------------------------------
# ingest, filter, report, export: single jobs
# ----------------------------------------------------------------------------------------------


def _single_job(
    pipeline: PipelineConfig, logs_dir: str, name: str, module: str, arguments: List[str], flags: Flags, steps_dir: str
) -> Launch:
    """One job on the single-job resources of the pipeline yaml, in the CPU environment."""
    environment = _environment_for_launch(CPU_ENVIRONMENT, steps_dir, flags)
    launch_name = new_launch_name(logs_dir, name)
    log = os.path.join(logs_dir, f"{launch_name}.log")
    if not flags.dry_run and not flags.local:
        os.makedirs(logs_dir, exist_ok=True)  # sbatch does not create the folder of --output
        say(f"  log: {log}")
    return Launch(
        mode=SINGLE,
        sbatch_arguments=sbatch_arguments(pipeline.single_job_slurm, name, log),
        job_arguments=[environment, module, _pipeline_yaml(pipeline)] + arguments + _sample_arguments(pipeline),
    )


def launch_ingest(pipeline: PipelineConfig, flags: Flags, steps_dir: str = DEFAULT_STEPS_DIR) -> Launch:
    """Plan ``ingest``: the checks that cost nothing run here, the copy runs in the job."""
    ingest.check_can_ingest(pipeline)
    say(f"ingest pipeline '{pipeline.name}' from {pipeline.raw_dir} into {pipeline.work_folder}")
    logs_dir = WorkFolder(pipeline.work_folder).pipeline_logs_dir
    return _single_job(pipeline, logs_dir, "ingest", "ingest", [], flags, steps_dir)


def launch_filter(pipeline: PipelineConfig, step_name: str, filter_name: str, flags: Flags, steps_dir: str = DEFAULT_STEPS_DIR) -> Launch:
    """Plan ``filter <step> <filter name>``: pass 2, which writes the row list."""
    filter_config = pipeline.filter(step_name, filter_name)
    work_folder = require_ingest(pipeline)
    check_row_lists_exist(filter_config.input, work_folder, f"filter {step_name}/{filter_name}")
    say(f"filter '{step_name}/{filter_name}' of pipeline '{pipeline.name}' on the rows: {', '.join(filter_config.input)}")
    return _single_job(
        pipeline, work_folder.logs_dir(step_name), f"filter-{filter_name}", "filtering", [step_name, filter_name], flags, steps_dir
    )


def launch_report(pipeline: PipelineConfig, flags: Flags, rows: Optional[Sequence[str]] = None, steps_dir: str = DEFAULT_STEPS_DIR) -> Launch:
    """Plan ``report``: statistics.json and the steps' own sections, on the rows of a row list (default: all)."""
    names = (ALL_ROWS,) if rows is None else tuple(rows)
    for name in names:
        check_row_list_name(name, pipeline.steps, "--rows")
    work_folder = require_ingest(pipeline)
    check_row_lists_exist(names, work_folder, "report")
    say(f"report of pipeline '{pipeline.name}' on the rows: {', '.join(names)}")
    arguments = ["--rows", ",".join(rows)] if rows is not None else []
    return _single_job(pipeline, work_folder.pipeline_logs_dir, "report", "report", arguments, flags, steps_dir)


def launch_export(pipeline: PipelineConfig, row_list: str, flags: Flags, steps_dir: str = DEFAULT_STEPS_DIR) -> Launch:
    """Plan ``export <row list>``: the rows of a row list as training files.

    Refused while a filter the row list is made from is not up to date: the files would hold other
    rows than the pipeline yaml describes.
    """
    check_row_list_name(row_list, pipeline.steps, "export")
    work_folder = require_ingest(pipeline)
    check_row_lists_exist((row_list,), work_folder, "export")
    problems = filters_not_up_to_date(pipeline, row_list)
    if problems:
        raise RunnerError(
            f"export: '{row_list}' is made from filters that are not up to date. Run them again, in this order:\n  "
            + "\n  ".join(problems)
        )
    say(f"export of pipeline '{pipeline.name}': the rows of {row_list} into {work_folder.export_dir(row_list)}")
    return _single_job(pipeline, work_folder.pipeline_logs_dir, "export", "export", [row_list], flags, steps_dir)


# ----------------------------------------------------------------------------------------------
# status
# ----------------------------------------------------------------------------------------------

NOT_RUN, UP_TO_DATE, OUT_OF_DATE = "not run", "up to date", "out of date"
NOT_FINISHED = "not finished"


@dataclass(frozen=True)
class FilterStatus:
    """One configured filter: whether it was run, and whether its row list still matches what made it."""

    name: str
    state: str  # NOT_RUN, UP_TO_DATE or OUT_OF_DATE
    reason: str = ""
    rows_in: Optional[int] = None
    rows_kept: Optional[int] = None


@dataclass(frozen=True)
class StepStatus:
    """One step: its shards and rows against its configured input."""

    name: str
    type: str
    input: Tuple[str, ...]
    input_problem: Optional[str]  # why the input rows are not known (a filter that was not run yet)
    shards_done: int
    shards_stale: int
    shards_failed: int
    shards_pending: int
    rows_asked: Optional[int]  # the input rows
    rows_computed: Optional[int]  # of those, the rows with a value
    rows_with_value: int  # rows with a value from any run, whatever its input
    rows_per_second: Optional[float]  # of one task, over the last write of every shard
    hours_left: Optional[float]  # for the pending rows, with the step's array_tasks running
    tasks: int
    failures: Tuple[Tuple[int, str], ...]  # (shard, error) of the shards whose last attempt failed
    filters: Tuple[FilterStatus, ...]


@dataclass(frozen=True)
class ExportStatus:
    """One export folder: its rows, and whether its row list is still the one it was made from."""

    folder: str
    state: str  # UP_TO_DATE, OUT_OF_DATE or NOT_FINISHED
    reason: str = ""
    row_list: Optional[str] = None
    rows: Optional[int] = None


@dataclass(frozen=True)
class PipelineStatus:
    """A whole pipeline. Counts only."""

    name: str
    work_folder: str
    rows: int
    shards: int
    changed_raw_files: Tuple[str, ...]
    steps: Tuple[StepStatus, ...]
    exports: Tuple[ExportStatus, ...] = ()


def _plain(value):
    """A value as it comes back from a yaml or json file (tuples become lists)."""
    return json.loads(json.dumps(value))


def _current_digest(name: str, work_folder: WorkFolder, digests: Dict[str, Optional[str]]) -> Optional[str]:
    """The digest of a row list as it is now, or None when it is not there. ``digests`` caches the answers."""
    if name not in digests:
        try:
            digests[name] = filtering.row_list_digest(rows_module.resolve_row_list(name, work_folder))
        except (rows_module.RowListError, StoreError):
            digests[name] = None
    return digests[name]


def filter_status(pipeline: PipelineConfig, step_name: str, filter_name: str, digests: Dict[str, Optional[str]]) -> FilterStatus:
    """Whether a filter was run, and whether its inputs and parameters are still what it was made from.

    ``digests`` caches the digest of every row list looked at (None: the row list is not there).
    """
    work_folder = WorkFolder(pipeline.work_folder)
    record = filtering.read_filter_record(work_folder, step_name, filter_name)
    if record is None or not os.path.isfile(work_folder.filter_row_list(step_name, filter_name)):
        return FilterStatus(filter_name, NOT_RUN)
    filter_config = pipeline.filter(step_name, filter_name)
    counts = record.get("counts", {})
    reasons = []
    recorded = {entry["name"]: entry["digest"] for entry in record.get("input", [])}
    if list(recorded) != list(filter_config.input):
        reasons.append("its input in the pipeline yaml changed")
    for name, digest in recorded.items():
        current_digest = _current_digest(name, work_folder, digests)
        if current_digest is None:
            reasons.append(f"its input '{name}' is no longer there")
        elif current_digest != digest:
            reasons.append(f"its input '{name}' changed after it ran")
    if _plain(record.get("parameters")) != _plain(filtering.filter_parameters(filter_config)):
        reasons.append("its parameters in the pipeline yaml changed")
    current = {step.name: step.fingerprint for step in pipeline.steps}
    for name, fingerprint in record.get("column_fingerprints", {}).items():
        if current.get(name) != fingerprint:
            reasons.append(f"the checkpoint or precision of step '{name}', whose columns it read, changed")
    state = OUT_OF_DATE if reasons else UP_TO_DATE
    return FilterStatus(filter_name, state, "; ".join(reasons), counts.get("input"), counts.get("kept"))


def step_status(pipeline: PipelineConfig, step: StepConfig, digests: Dict[str, Optional[str]]) -> StepStatus:
    """The status of one step against its configured input."""
    work_folder = WorkFolder(pipeline.work_folder)
    shards = work_folder.shard_indices()
    try:
        wanted, input_problem = input_row_keys(step.input, work_folder), None
        units = step_units(work_folder, step, wanted)
    except rows_module.RowListError as error:
        input_problem, units = str(error).split(" (no ")[0], None  # without the file path

    stale = failed = done = pending = 0
    failures = []
    rows_with_any_value = rows_timed = 0
    seconds = 0.0
    for position, shard in enumerate(shards):
        failure = read_failure(work_folder, step.name, shard)
        state = shard_state(work_folder, step.name, shard, step.fingerprint)
        if state == DONE:
            marker = read_marker(work_folder, step.name, shard)
            rows_with_any_value += int(marker.get("rows_with_value", 0))
            rows_timed += int(marker.get("rows_computed", 0))
            seconds += float(marker.get("seconds", 0.0))
        if failure is not None:
            failures.append((shard, f"{failure.get('error')}: {failure.get('message')}"))
        if state == STALE:
            stale += 1
        elif failure is not None:
            failed += 1
        elif units is not None and units[position].rows_pending:
            pending += 1
        elif units is not None and units[position].rows_in_input:
            done += 1

    rows_asked = rows_computed = hours_left = None
    rows_per_second = rows_timed / seconds if seconds > 0 and rows_timed else None
    if units is not None:
        rows_asked = sum(unit.rows_in_input for unit in units)
        rows_computed = rows_asked - sum(unit.rows_pending for unit in units)
        if rows_per_second:
            hours_left = (rows_asked - rows_computed) / rows_per_second / step.array_tasks / 3600
    return StepStatus(
        name=step.name,
        type=step.type,
        input=step.input,
        input_problem=input_problem,
        shards_done=done,
        shards_stale=stale,
        shards_failed=failed,
        shards_pending=pending,
        rows_asked=rows_asked,
        rows_computed=rows_computed,
        rows_with_value=rows_with_any_value,
        rows_per_second=rows_per_second,
        hours_left=hours_left,
        tasks=step.array_tasks,
        failures=tuple(failures),
        filters=tuple(filter_status(pipeline, step.name, name, digests) for name in step.filters),
    )


def filters_not_up_to_date(pipeline: PipelineConfig, row_list: str) -> List[str]:
    """The filters a row list is made from that are not up to date, each with its state, first input first.

    Those are the row list's own filter, the filters of its inputs, of theirs, and so on. A filter
    whose input was made again shows as out of date itself, so the whole chain is looked at.
    """
    digests: Dict[str, Optional[str]] = {}
    problems: List[str] = []
    seen = set()

    def look_at(name: str) -> None:
        if name == ALL_ROWS or name in seen:
            return
        seen.add(name)
        step_name, _, filter_name = name.partition("/")
        for input_name in pipeline.filter(step_name, filter_name).input:
            look_at(input_name)
        status = filter_status(pipeline, step_name, filter_name, digests)
        if status.state != UP_TO_DATE:
            problems.append(f"{name}: {status.state}" + (f" ({status.reason})" if status.reason else ""))

    look_at(row_list)
    return problems


def export_statuses(pipeline: PipelineConfig, digests: Dict[str, Optional[str]]) -> Tuple[ExportStatus, ...]:
    """Every export folder of the work folder: whether it finished and whether its row list changed since."""
    work_folder = WorkFolder(pipeline.work_folder)
    statuses = []
    for folder, record in export.read_export_records(work_folder):
        if record is None:
            statuses.append(ExportStatus(folder, NOT_FINISHED))
            continue
        row_list = record["row_list"]
        current_digest = _current_digest(row_list, work_folder, digests)
        reason = ""
        if current_digest is None:
            reason = f"its row list '{row_list}' is no longer there"
        elif current_digest != record["row_list_digest"]:
            reason = f"its row list '{row_list}' changed after the export"
        statuses.append(ExportStatus(folder, OUT_OF_DATE if reason else UP_TO_DATE, reason, row_list, record["rows"]))
    return tuple(statuses)


def pipeline_status(pipeline: PipelineConfig) -> PipelineStatus:
    """The status of every step and filter of an ingested pipeline."""
    work_folder = require_ingest(pipeline)
    manifest = ingest.read_manifest(work_folder)
    digests: Dict[str, Optional[str]] = {}
    return PipelineStatus(
        name=pipeline.name,
        work_folder=pipeline.work_folder,
        rows=int(manifest["rows"]),
        shards=len(work_folder.shard_indices()),
        changed_raw_files=tuple(ingest.changed_raw_files(pipeline)),
        steps=tuple(step_status(pipeline, step, digests) for step in pipeline.steps),
        exports=export_statuses(pipeline, digests),
    )


def format_status(status: PipelineStatus) -> str:
    """The lines ``status`` prints. Counts only, never text."""
    lines = [
        f"Pipeline '{status.name}' in {status.work_folder}",
        f"  ingested: {status.rows:,} rows in {status.shards} shard(s)",
    ]
    if status.changed_raw_files:
        lines.append("  WARNING: raw files changed since the ingest; the row ids of their rows now point at other text:")
        lines.extend(f"    {entry}" for entry in status.changed_raw_files)
    else:
        lines.append("  raw files: unchanged since the ingest")
    if not status.steps:
        lines.append("  no steps are configured")
    for step in status.steps:
        lines.append("")
        lines.append(f"Step '{step.name}' ({step.type})   input: {', '.join(step.input)}")
        lines.append(
            f"  shards: {step.shards_done} done, {step.shards_stale} stale, {step.shards_failed} failed, {step.shards_pending} pending"
        )
        if step.input_problem:
            lines.append(f"  rows:   the input is not known yet ({step.input_problem}); {step.rows_with_value:,} rows have a value")
        else:
            share = f" ({100 * step.rows_computed / step.rows_asked:.1f}%)" if step.rows_asked else ""
            lines.append(f"  rows:   {step.rows_computed:,} of {step.rows_asked:,} input rows have a value{share}")
            if step.rows_with_value != step.rows_computed:
                lines.append(f"          {step.rows_with_value:,} rows have a value in all (other inputs were run too)")
        if step.rows_per_second:
            left = ""
            if step.hours_left:
                left = f"; about {step.hours_left:.1f} hours left with {step.tasks} task(s)"
            lines.append(f"  speed:  {step.rows_per_second:,.0f} rows per second per task{left}")
        if step.shards_stale:
            lines.append("  stale:  made by another checkpoint or precision; compute refuses the step without --rerun-stale")
        for shard, error in step.failures:
            lines.append(f"  failed: shard {shard}: {error}")
        for one_filter in step.filters:
            if one_filter.state == NOT_RUN:
                lines.append(f"  filter {one_filter.name}: not run")
            else:
                reason = f" ({one_filter.reason})" if one_filter.reason else ""
                lines.append(
                    f"  filter {one_filter.name}: {one_filter.rows_kept:,} kept of {one_filter.rows_in:,}; {one_filter.state}{reason}"
                )
    if status.exports:
        lines.append("")
        lines.append("Exports")
    for one_export in status.exports:
        if one_export.state == NOT_FINISHED:
            lines.append(f"  {one_export.folder}: not finished (no {EXPORT_RECORD_NAME}); export it again")
        else:
            reason = f" ({one_export.reason})" if one_export.reason else ""
            lines.append(f"  {one_export.row_list}: {one_export.rows:,} rows in {one_export.folder}; {one_export.state}{reason}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# The command line
# ----------------------------------------------------------------------------------------------

USAGE = """bash dataset_preprocessing/launch.sh <command> <pipeline yaml> [...]
  ingest  <yaml>                                         copy the raw files into shards (once per pipeline)
  compute <yaml> <step> [--rows <row list>[,...]] [--gres gpu:<type>:1] [--rerun-stale]
                                                         pass 1 of one step, for the input rows without a value;
                                                         resume is the same command
  filter  <yaml> <step> <filter name>                    pass 2: the row list of a configured filter
  report  <yaml> [--rows <row list>[,...]]               statistics.json and what each step adds to its report page
  serve   <yaml> [--host <address>] [--port <number>]    the report pages, one per step, served here (not a job)
  export  <yaml> <row list>                              training files: the rows of a row list as text, one row per line
  status  <yaml>                                         what is done, stale, failed and pending
options of compute:
  --rows <row list>[,...]   in place of the step's input: all, <step>/<filter name>;
                            several, separated by commas, mean the rows that are in every one
  --gres gpu:<type>:1       in place of the step's slurm.gres, for this launch
  --rerun-stale             recompute shards made by another checkpoint or precision
environment flags:
  SAMPLE=1                  address the sample (its own work folder, <pipeline name>_sample)
  DRYRUN=1                  print the sbatch command; write and submit nothing
  LIMIT_SHARDS=<n>          compute only the first n pending shards (1: the pilot of a new step)
  LOCAL=1                   run here, without Slurm; LOCAL_WORKERS=<n> runs a compute in n processes"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="launch.sh", usage=USAGE, add_help=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        command = commands.add_parser(name, prog=f"launch.sh {name}", usage=USAGE, add_help=False)
        command.add_argument("pipeline_yaml")
        if name in ("compute", "filter"):
            command.add_argument("step")
        if name in ("compute", "report"):
            command.add_argument("--rows", default=None)
        if name == "compute":
            command.add_argument("--gres", default=None)
            command.add_argument("--rerun-stale", action="store_true")
        if name == "filter":
            command.add_argument("filter_name")
        if name == "export":
            command.add_argument("row_list")
    return parser


def main(arguments: Optional[Sequence[str]] = None, steps_dir: str = DEFAULT_STEPS_DIR) -> int:
    """``python -m dataset_preprocessing.core.runner <command> <pipeline yaml> [...]``; see the module docstring."""
    options = _parser().parse_args(arguments)
    try:
        pipeline = load_pipeline(options.pipeline_yaml, steps_dir=steps_dir)
        if options.command == "status":
            print(format_status(pipeline_status(pipeline)))
            return 0
        flags = Flags.from_environment()
        rows = None if getattr(options, "rows", None) is None else parse_row_list_names(options.rows)
        if options.command == "ingest":
            launch = launch_ingest(pipeline, flags, steps_dir)
        elif options.command == "compute":
            launch = launch_compute(pipeline, options.step, flags, rows, options.gres, options.rerun_stale, steps_dir)
        elif options.command == "filter":
            launch = launch_filter(pipeline, options.step, options.filter_name, flags, steps_dir)
        elif options.command == "report":
            launch = launch_report(pipeline, flags, rows, steps_dir)
        else:
            launch = launch_export(pipeline, options.row_list, flags, steps_dir)
    except PipelineError as error:
        say(f"{options.command}: {error}")
        return 1
    print(launch.as_bash())
    return 0


if __name__ == "__main__":
    sys.exit(main())
