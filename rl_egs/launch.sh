#!/bin/bash
# Launch the RL steps from a login node (feature 19_verl_setup). The RL counterpart of egs/launch.sh, which it doesn't use.
#
#   bash rl_egs/launch.sh <data|score|filter|train> <yaml> [overrides...]
#
# train: one job per grid point -> <output_root>/<run_name>[-<idx>]/ (output_root defaults to <experiment folder>/outputs)
#   bash rl_egs/launch.sh train rl_egs/mmtc/fr-en/rl_grpo.yaml
#   bash rl_egs/launch.sh train rl_egs/mmtc/fr-en/rl_grpo.yaml train.learning_rate=1e-5,3e-5       # comma list -> grid
#   bash rl_egs/launch.sh train <run folder>/rl_run_config.yaml [slurm.* overrides]     # continue a run that stopped
#
# data: train and dev text files -> <dataset>.base.parquet and <dataset>.dev.parquet beside the dataset yaml that the
# experiment's defaults name (or give that yaml itself). Once per dataset; runs here, never overwrites a file.
#   bash rl_egs/launch.sh data rl_egs/mmtc/fr-en/rl_grpo.yaml
#
# score, filter: not built yet (group F of features/19_verl_setup/todo.md)
#
# LOCAL=1 runs the jobs here, one after another (on a GPU node); DRYRUN=1 writes the run folders and prints the sbatch
# command without submitting. HFMT_DATA_ROOT comes from the yaml folder's untracked local_setting.sh.
set -eo pipefail

# 1. Arguments: the kind, then the yaml (relative to the current dir or the repo root, or absolute).
usage="usage: bash rl_egs/launch.sh <data|score|filter|train> <yaml> [overrides...]"
kind=$1
case "$kind" in
    data|train) ;;
    score|filter) echo "rl_egs/launch.sh: '$kind' is not built yet (features/19_verl_setup/todo.md)" >&2; exit 1 ;;
    *) echo "$usage" >&2; exit 1 ;;
esac
shift
export HFMT_ROOT=${HFMT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
if [ -f "$1" ]; then yaml=$(realpath "$1")
elif [ -n "$1" ] && [ -f "${HFMT_ROOT}/$1" ]; then yaml=$(realpath "${HFMT_ROOT}/$1")
else
    echo "$usage  (not found: '$1')" >&2
    exit 1
fi
shift
if [ "$kind" = train ] && [ -z "$DRYRUN" ] && [ ! -f "${HFMT_ROOT}/hfmt/rl_translation.py" ]; then     # remove with group D
    echo "rl_egs/launch.sh: training is not built yet (hfmt/rl_translation.py); use DRYRUN=1 to check a config" >&2
    exit 1
fi

# 2. Machine-specific settings from the yaml's folder. Unset first, so that a value left in your shell isn't used.
unset HFMT_DATA_ROOT
if [ -f "$(dirname "$yaml")/local_setting.sh" ]; then source "$(dirname "$yaml")/local_setting.sh"; fi

# 3. rl_grid.py and rl_data.py need little; the jobs run in the config's own `env`, which rl_egs/job.sh activates.
export HFMT_ENV=hfmt-core-tfmr-5.18
source "${HFMT_ROOT}/install/path.sh"
export PYTHONPATH="${HFMT_ROOT}"
cd "${HFMT_ROOT}"

if [ "$kind" = data ]; then exec python -m hfmt.rl_data "$yaml" "$@"; fi

# 4. Check everything and write the job folders; sets JOBS and SBATCH_ARGS. Any problem exits here.
jobs=$(python -m hfmt.rl_grid "$yaml" "$@")
eval "$jobs"

# 5. Run the jobs: job i (array task i) works on JOBS[i].
job=(rl_egs/job.sh "$kind")
if [ -n "${LOCAL}" ]; then
    for i in "${!JOBS[@]}"; do
        log="${JOBS[$i]}/local.log"
        echo "job $i: ${JOBS[$i]}" >&2
        SLURM_ARRAY_TASK_ID=$i bash "${job[@]}" "${JOBS[@]}" >> "$log" 2>&1 || echo "job $i failed (see $log)" >&2
    done
elif [ -n "${DRYRUN}" ]; then
    echo sbatch "${SBATCH_ARGS[@]}" "${job[@]}" "${JOBS[@]}"
else
    sbatch "${SBATCH_ARGS[@]}" "${job[@]}" "${JOBS[@]}"
fi
