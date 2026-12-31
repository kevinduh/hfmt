#!/bin/bash
# Launch the RL steps from a login node (feature 19_verl_setup). The RL counterpart of egs/launch.sh, which it doesn't use.
#
#   bash rl_egs/launch.sh <data|score|train|inf> <yaml> [overrides...]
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
# Optional, to train on sources that are neither too easy nor too hard for the checkpoint:
# score: a GPU job samples and scores translations of a random subset -> <dataset>.scores.<score.name or run_name>.parquet
#   bash rl_egs/launch.sh score rl_egs/mmtc/fr-en/rl_grpo.yaml       # the same again continues a job that stopped
# data with filter=<option of rl_conf/filter/>: picks from these scores -> <dataset>.<option>.parquet, for train_parquet
#   bash rl_egs/launch.sh data rl_egs/mmtc/fr-en/rl_grpo.yaml filter=medium
#
# inf: decode the test sets with a finished run's model/ -> <run folder>/inf/<inf_name>/ (test<i>.pred.trg, scores.json)
#   bash rl_egs/launch.sh inf <run folder>/rl_run_config.yaml [overrides]     # as egs/launch.sh inf, e.g. decode.num_beams=5
#
# LOCAL=1 runs the jobs here, one after another (on a GPU node); DRYRUN=1 writes the run folders and prints the sbatch
# command without submitting. HFMT_DATA_ROOT comes from the yaml folder's untracked local_setting.sh.
set -eo pipefail

# 1. Arguments: the kind, then the yaml (relative to the current dir or the repo root, or absolute).
usage="usage: bash rl_egs/launch.sh <data|score|train|inf> <yaml> [overrides...]"
kind=$1
case "$kind" in
    data|score|train|inf) ;;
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

# 2. Machine-specific settings from the yaml's folder. Unset first, so that a value left in your shell isn't used.
unset HFMT_DATA_ROOT
if [ -f "$(dirname "$yaml")/local_setting.sh" ]; then source "$(dirname "$yaml")/local_setting.sh"; fi

# 3. rl_grid.py and rl_data.py need little; the jobs run in the config's own `env`, which rl_egs/job.sh activates.
export HFMT_ENV=hfmt-core-tfmr-5.18
source "${HFMT_ROOT}/install/path.sh"
export PYTHONPATH="${HFMT_ROOT}"
cd "${HFMT_ROOT}"

if [ "$kind" = data ]; then exec python -m hfmt.rl_data data "$yaml" "$@"; fi

# 4. Check everything and write the job folders; sets JOBS and SBATCH_ARGS. Any problem exits here.
jobs=$(python -m hfmt.rl_grid "$kind" "$yaml" "$@")
eval "$jobs"

# 5. Run the jobs: job i (array task i) works on JOBS[i]. Inference is the SFT side's job: no verl, no MPS.
job=(rl_egs/job.sh "$kind")
if [ "$kind" = inf ]; then job=(egs/job.sh inf); fi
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
