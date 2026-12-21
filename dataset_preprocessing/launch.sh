#!/bin/bash
# Launch one command of the dataset preprocessing pipeline from a login node:
#
#   bash dataset_preprocessing/launch.sh <command> <pipeline yaml> [...]
#
# The commands, their options and the environment flags: README.md, "Running a pipeline". A wrong
# command line prints their summary (USAGE in core/runner.py).
#
# How it works: core/runner.py checks the request and prints the sbatch options and the arguments of
# job.sh; this script submits them and returns. compute, filter, report, ingest and export are
# jobs; status and serve run here. Machine-specific settings (HFMT_PREPROCESS_*) come from the untracked
# dataset_preprocessing/local_setting.sh (copy local_setting.sh.example).
set -eo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HFMT_ROOT="$(dirname "$here")"

switched_on() { [ -n "${1:-}" ] && [ "$1" != 0 ]; }

# 1. Machine-specific settings.
if [ -f "$here/local_setting.sh" ]; then source "$here/local_setting.sh"; fi

# 2. The runner runs in the CPU environment, by path. Nothing from the caller's Python setup is used.
python="$here/core/env/bin/python"
if [ ! -x "$python" ]; then
    echo "launch.sh: the CPU environment is not installed (no $python)." >&2
    echo "Run: bash dataset_preprocessing/install.sh cpu" >&2
    exit 1
fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1

# 3. Arguments: the command, then the pipeline yaml (relative to the current folder or the repo root, or absolute).
#    Without both, the runner refuses the command line and prints the summary. It also refuses an unknown command.
if [ "$#" -lt 2 ]; then
    cd "$HFMT_ROOT"
    exec "$python" -m dataset_preprocessing.core.runner "$@"
fi
command="$1"
if [ -f "$2" ]; then yaml="$(realpath "$2")"
elif [ -f "$HFMT_ROOT/$2" ]; then yaml="$(realpath "$HFMT_ROOT/$2")"
else
    echo "launch.sh: there is no pipeline yaml at '$2'." >&2
    exit 1
fi
shift 2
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
