#!/bin/bash
# One job of a dataset_preprocessing launch:
#
#   bash dataset_preprocessing/job.sh <environment folder> <module> [arguments...]
#
# Started by launch.sh: as one task of an sbatch array (compute), as a single sbatch job (ingest,
# filter, report, export) or directly with LOCAL=1. It puts the environment's bin/ folder first on
# PATH, then runs
#
#   python -m dataset_preprocessing.core.<module> [arguments...]
#
#   worker <plan file>      the shards of this array task ($SLURM_ARRAY_TASK_ID, 0 when run by hand)
#   ingest | filtering | report | export <pipeline yaml> ...
#
# It runs in the folder it is started in, which must be the repo folder (launch.sh passes
# sbatch --chdir). It does not read HFMT_ROOT, so a value left in a shell profile for another
# checkout cannot make a job run that checkout's code.
#
# A requeued task (node failure, preemption) starts again from the top: the worker skips the shards
# that are done. Waiting for a GPU happens inside the worker (core/worker.py).
set -eo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: bash dataset_preprocessing/job.sh <environment folder> <module> [arguments...]" >&2
    exit 2
fi
environment="$1"
module="$2"
shift 2
if [ ! -f dataset_preprocessing/core/worker.py ]; then
    echo "job.sh: $PWD is not the repo folder (no dataset_preprocessing/core/worker.py in it)." >&2
    echo "Launch through dataset_preprocessing/launch.sh, or cd to the repo folder first." >&2
    exit 1
fi

# Machine-specific settings: the pipeline yaml reads HFMT_PREPROCESS_* from the environment.
if [ -f dataset_preprocessing/local_setting.sh ]; then
    source dataset_preprocessing/local_setting.sh
fi

if [ ! -x "$environment/bin/python" ]; then
    echo "job.sh: there is no environment at $environment (no bin/python)." >&2
    exit 1
fi
export PATH="$environment/bin:$PATH"
# Only the environment's own packages: nothing from the caller's PYTHONPATH or ~/.local.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

echo "job.sh: $(date '+%Y-%m-%d %H:%M:%S') on $(hostname), job ${SLURM_JOB_ID:-local}, task ${SLURM_ARRAY_TASK_ID:-0}," \
     "restart ${SLURM_RESTART_COUNT:-0}: $module"

exec python -m "dataset_preprocessing.core.$module" "$@"
