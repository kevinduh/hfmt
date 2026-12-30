#!/bin/bash
# One RL job (feature 19_verl_setup):  bash rl_egs/job.sh <train|score> <run folder>...
# Started by rl_egs/launch.sh, as an sbatch array or with LOCAL=1; array task i works on folder number i.
# It activates the environment of the saved config, prepares the GPU for verl, and runs hfmt.rl_translation or
# hfmt.rl_data score. A job that Slurm started again continues by itself, from what the run folder holds.
cd "${HFMT_ROOT}" || exit 1
kind=$1
shift
case "$kind" in
    train) command=(hfmt.rl_translation) ;;
    score) command=(hfmt.rl_data score) ;;
    *) echo "usage: bash rl_egs/job.sh <train|score> <run folder>..." >&2; exit 1 ;;
esac
shift "${SLURM_ARRAY_TASK_ID:-0}"
run_dir=$1

HFMT_ENV=$(sed -n 's/^env: *//p' "$run_dir/rl_run_config.yaml")
if [ -z "$HFMT_ENV" ]; then echo "job.sh: no env in $run_dir/rl_run_config.yaml" >&2; exit 1; fi
export HFMT_ENV
source "${HFMT_ROOT}/install/path.sh" || exit 1
export PYTHONPATH="${HFMT_ROOT}"
echo "job.sh: env $HFMT_ENV, $(hostname), $(nvidia-smi --query-gpu=name,compute_mode --format=csv,noheader | paste -sd ';')"

# Slurm's job folder on the node's own disk; outside Slurm, one of our own.
own_tmpdir=
if [ -z "$TMPDIR" ] || [ -z "$SLURM_JOB_ID" ]; then own_tmpdir=$(mktemp -d); export TMPDIR=$own_tmpdir; fi

# 1. Slurm also sets the AMD variable, and verl refuses to run with both.
unset ROCR_VISIBLE_DEVICES

# 2. Tasks that start together race for exclusive-process GPUs (see egs/job.sh): wait until ours is usable.
for try in 1 2 3 4 5 6; do
    err=$(python -c "import torch; torch.zeros(1, device='cuda')" 2>&1) && break
    if [ "$try" = 6 ]; then echo "$err" >&2; echo "job.sh: GPU still not usable after $try tries" >&2; exit 1; fi
    echo "job.sh: GPU not usable (try $try); retrying in 30 s" >&2
    sleep 30
done

# 3. verl's trainer and vLLM are two processes on one GPU, which exclusive-process mode refuses. NVIDIA's MPS lets the
#    processes of this job share it. Its clients number the GPUs from 0.
export CUDA_MPS_PIPE_DIRECTORY=$TMPDIR/mps_pipe CUDA_MPS_LOG_DIRECTORY=$TMPDIR/mps_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
cleanup() {
    echo quit | timeout 60 nvidia-cuda-mps-control > /dev/null 2>&1
    if [ -n "$own_tmpdir" ]; then rm -rf "$own_tmpdir"; fi
}
trap cleanup EXIT
if ! nvidia-cuda-mps-control -d; then echo "job.sh: MPS doesn't start on $(hostname)" >&2; exit 1; fi
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((${#gpus[@]} - 1))); export CUDA_VISIBLE_DEVICES
fi
if ! python -c "
import subprocess, sys, torch
held = torch.zeros(1, device='cuda')
sys.exit(subprocess.run([sys.executable, '-c', 'import torch; torch.zeros(1, device=\"cuda\")']).returncode)"; then
    echo "job.sh: two processes can't share the GPU on $(hostname), although MPS runs; see $CUDA_MPS_LOG_DIRECTORY" >&2
    exit 1
fi

# 4. A Ray of this job's own, not one found in /tmp/ray.
export RAY_ADDRESS=local RAY_TMPDIR=$TMPDIR

export PYTHONUNBUFFERED=1      # what Ray's processes print reaches the log at once
# Not exec: the EXIT trap has to stop MPS afterwards.
python -m "${command[@]}" "$run_dir"
