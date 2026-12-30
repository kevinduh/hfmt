#!/bin/bash
# Check of a verl environment (feature 18, groups F and G): a merged checkpoint decoded with Transformers in the core
# environment (control), then with Transformers and vLLM in the verl one. Made-up sentences; nothing goes to W&B.
# Submit from the repo root, with the core environment active, so that its CUDA 12.8 modules are passed on to the job:
#
#   export HFMT_ENV=hfmt-core-tfmr-5.18; source install/path.sh
#   sbatch features/18_multi_env/check_generate.sh <verl env> <merged checkpoint> <output folder> [attention]
#SBATCH --partition=gpu --gres=gpu:l40s:1 --cpus-per-task=4 --mem=40G --time=00:40:00
#SBATCH --job-name=p18_generate --output=%x-%j.out
set -o pipefail
verl_env=$1; checkpoint=$2; out=$3; attention=${4:-sdpa}
export HFMT_ROOT=$PWD
echo "LD_LIBRARY_PATH passed on to the job: $LD_LIBRARY_PATH"
mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,compute_mode --format=csv

in_env() (   # in_env <env> <arguments of check_generate.py run>: in a subshell, so each starts from the job's own setting
    export HFMT_ENV=$1; shift
    source install/path.sh || exit 1
    export PYTHONPATH=$HFMT_ROOT
    for try in 1 2 3 4 5 6; do    # exclusive-process GPUs, as in egs/job.sh
        python -c "import torch; torch.zeros(1, device='cuda')" 2>/dev/null && break
        echo "GPU not usable (try $try)"; sleep 20
    done
    echo "== $HFMT_ENV: $*"
    python features/18_multi_env/check_generate.py run "$@" && echo "PASSED $HFMT_ENV $1" || echo "FAILED $HFMT_ENV $1"
)
in_env hfmt-core-tfmr-5.18 hf "$checkpoint" "$out/control.json"
in_env "$verl_env" hf "$checkpoint" "$out/hf.json" "$attention"
in_env "$verl_env" vllm "$checkpoint" "$out/vllm.json"
env/hfmt-core-tfmr-5.18/bin/python features/18_multi_env/check_generate.py compare "$out/control.json" "$out/hf.json" "$out/vllm.json"
