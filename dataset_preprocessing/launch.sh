#!/bin/bash
# Launch one command of the dataset preprocessing pipeline from a login node (feature 17).
#
#   bash dataset_preprocessing/launch.sh <command> <pipeline yaml> [...]
#
#   ingest  <yaml>                         copy the raw files into shards (once per pipeline)
#   compute <yaml> <step> [--rows <row list>[,...]] [--gres gpu:<type>:1] [--rerun-stale]
#                                          pass 1 of one step, for the rows of its input that have
#                                          no value yet: one sbatch array, one task per share of
#                                          the pending shards. Resume is the same command.
#   filter  <yaml> <step> <filter name>    pass 2: writes the row list of a configured filter
#   report  <yaml> [--rows <row list>[,...]]
#                                          writes report/statistics.json (numbers only) and what each
#                                          step adds to its report page (report/sections.json)
#   serve   <yaml> [--host <address>] [--port <number>]
#                                          the report pages, served on this machine until Ctrl-C: one
#                                          page per step, with its columns, filters to try on all
#                                          rows, and the rows they cut. Not a job; run it where the
#                                          reports are looked at, on the work folder that is there.
#   subset  <yaml> <subset yaml>           training files from row lists
#   status  <yaml>                         shards done, stale, failed and pending per step, rows
#                                          computed, speed, hours left; filters; changed raw files
#
# A step is always named: there is no way to launch a group of steps. One step is launched at a
# time; launching the same step again while its jobs still run wastes work (both compute the same rows).
#
#   --rows <row list>[,...]   in place of the step's input: all, <step>/<filter name>, subsets/<name>;
#                             several, separated by commas, mean the rows that are in every one
#   --gres gpu:<type>:1       in place of the step's slurm.gres, for this launch (tools/gpu_free.sh
#                             shows which type is free); shards already done are skipped
#   --rerun-stale             recompute shards made by another checkpoint or precision
#
# Environment flags:
#   SAMPLE=1          address the sample (its own work folder, <pipeline name>_sample)
#   DRYRUN=1          print the sbatch command; write and submit nothing
#   LIMIT_SHARDS=<n>  compute only the first n pending shards (1: the pilot of a new step)
#   LOCAL=1           run here, without Slurm (tests and development); LOCAL_WORKERS=<n> runs a
#                     compute in n processes
#
# How it works: core/runner.py checks the request and prints the sbatch options and the arguments of
# job.sh; this script submits them and returns. compute, filter, report, ingest and subset are
# jobs; status and serve run here. Machine-specific settings (HFMT_PREPROCESS_*) come from the untracked
# dataset_preprocessing/local_setting.sh (copy local_setting.sh.example).
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HFMT_ROOT="$(dirname "$here")"

usage() {
    sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    echo "environment flags: SAMPLE=1  DRYRUN=1  LIMIT_SHARDS=<n>  LOCAL=1  LOCAL_WORKERS=<n>" >&2
}
switched_on() { [ -n "${1:-}" ] && [ "$1" != 0 ]; }

# 1. Arguments: the command, then the pipeline yaml (relative to the current folder or the repo root, or absolute).
command="${1:-}"
case "$command" in
    ingest|compute|filter|report|serve|subset|status) ;;
    *) usage; exit 2 ;;
esac
if [ -z "${2:-}" ]; then usage; exit 2; fi
if [ -f "$2" ]; then yaml="$(realpath "$2")"
elif [ -f "$HFMT_ROOT/$2" ]; then yaml="$(realpath "$HFMT_ROOT/$2")"
else
    echo "launch.sh: there is no pipeline yaml at '$2'." >&2
    exit 1
fi
shift 2

# 2. Machine-specific settings.
if [ -f "$here/local_setting.sh" ]; then source "$here/local_setting.sh"; fi

# 3. The runner runs in the CPU environment, by path. Nothing from the caller's Python setup is used.
python="$here/core/env/bin/python"
if [ ! -x "$python" ]; then
    echo "launch.sh: the CPU environment is not installed (no $python)." >&2
    echo "Run: bash dataset_preprocessing/install.sh cpu" >&2
    exit 1
fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
cd "$HFMT_ROOT"

# 4. status runs here and prints.
if [ "$command" = status ]; then
    exec "$python" -m dataset_preprocessing.core.runner status "$yaml" "$@"
fi

# 4b. serve runs here too, until it is stopped: the report pages of the pipeline.
if [ "$command" = serve ]; then
    if ! "$python" -c "import fastapi, uvicorn" 2>/dev/null; then
        echo "launch.sh: the report server needs fastapi and uvicorn, which this CPU environment was installed without." >&2
        echo "Add them (their versions are in core/environment.yaml): $python -m pip install fastapi uvicorn" >&2
        exit 1
    fi
    exec "$python" -m dataset_preprocessing.core.report_server "$yaml" "$@"
fi

# 5. The runner checks everything, writes the plan of a compute, and prints bash that sets MODE,
#    SBATCH_ARGS, JOB_ARGS, TASKS and LOCAL_LOGS (see its docstring). Any problem exits here, before
#    anything is submitted.
plan="$("$python" -m dataset_preprocessing.core.runner "$command" "$yaml" "$@")"
eval "$plan"
job="$here/job.sh"
# A job runs in the repo folder: this shell is there already (LOCAL=1), and sbatch is told so.
submit=(sbatch --chdir="$HFMT_ROOT" "${SBATCH_ARGS[@]}" "$job" "${JOB_ARGS[@]}")

if [ "$MODE" = none ]; then
    exit 0
elif switched_on "${DRYRUN:-}"; then
    printf '%q ' "${submit[@]}"
    printf '\n'
elif switched_on "${LOCAL:-}" && [ "$MODE" = single ]; then
    bash "$job" "${JOB_ARGS[@]}"
elif switched_on "${LOCAL:-}"; then
    # The tasks of a compute, side by side. Each appends to its own log, as under Slurm.
    pids=()
    for ((task = 0; task < TASKS; task++)); do
        SLURM_ARRAY_TASK_ID=$task bash "$job" "${JOB_ARGS[@]}" >> "${LOCAL_LOGS[$task]}" 2>&1 &
        pids+=($!)
    done
    failed=0
    for task in "${!pids[@]}"; do
        if wait "${pids[$task]}"; then
            echo "task $task finished (${LOCAL_LOGS[$task]})" >&2
        else
            echo "task $task FAILED (see ${LOCAL_LOGS[$task]})" >&2
            failed=1
        fi
    done
    exit $failed
else
    "${submit[@]}"
fi
