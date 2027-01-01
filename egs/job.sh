#!/bin/bash
# One job of a launch (features 08-12, 16, 20):
#   bash egs/job.sh <sft|sft_resume|cpt|cpt_resume|train_seq2seq|train_seq2seq_resume|inf|merge> <folder>...
# Started by egs/launch.sh, as an sbatch array or with LOCAL=1. Each array task picks folder number
# $SLURM_ARRAY_TASK_ID of the folders given (0 when run by hand) and runs one Python entry point:
#   sft         hfmt.sft_translation on <folder>/run_config.yaml   (a run folder; writes into it)
#   sft_resume  the same, continuing from the folder's last checkpoint (HFMT_SFT_RESUME=1)
#   cpt         hfmt.cpt_monotext_bitext on <folder>/run_config.yaml   (a CPT run folder; writes into it)
#   cpt_resume  the same, continuing from the folder's last checkpoint (HFMT_SFT_RESUME=1)
#   train_seq2seq         hfmt.train_seq2seq on <folder>/run_config.yaml   (a seq2seq run folder; writes into it)
#   train_seq2seq_resume  the same, continuing from the folder's last checkpoint (HFMT_SFT_RESUME=1)
#   inf         hfmt.inf_translation on <folder>/inf_config.yaml   (an inference folder; writes into it)
#   merge       hfmt.merge_model <folder>                          (a run folder; writes model_merged/)
# Under Slurm it first waits until its GPU is usable, and a requeued training task continues from its
# folder's last checkpoint (<kind>_resume) instead of starting over.
# It runs in the conda environment named by `env` in the folder's saved config.
cd "${HFMT_ROOT}" || exit 1
kind=$1
shift
shift "${SLURM_ARRAY_TASK_ID:-0}"

# The environment. Read with sed: no Python is active yet, and grid.py saves `env` as a plain top-level line.
config="$1/run_config.yaml"; [ "$kind" = inf ] && config="$1/inf_config.yaml"
HFMT_ENV=$(sed -n 's/^env: *//p' "$config")
if [ -z "$HFMT_ENV" ]; then echo "job.sh: no env in $config (saved before feature 18?)" >&2; exit 1; fi
export HFMT_ENV
source "${HFMT_ROOT}/install/path.sh" || exit 1
export PYTHONPATH="${HFMT_ROOT}"
python - <<'PY'
import importlib.metadata as m, os, platform
found = {d.metadata["Name"].lower(): d.version for d in m.distributions()}
names = ("torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets", "vllm", "verl")
print(f"job.sh: env {os.environ['HFMT_ENV']}: python {platform.python_version()},",
      ", ".join(f"{n} {found[n]}" for n in names if n in found), flush=True)
PY

# GPUs in exclusive-process mode (one process per GPU) make tasks that start at the
# same moment race for GPUs, and a loser fails with "CUDA-capable device(s) is/are busy or
# unavailable". Slurm doesn't retry a task that failed on its own, so wait here, before
# anything is written (e.g. a W&B run).
if [ -n "${SLURM_JOB_ID}" ]; then
    for try in 1 2 3 4 5 6; do
        err=$(python -c "import torch; torch.zeros(1, device='cuda')" 2>&1) && break
        if [ "$try" = 6 ]; then echo "$err" >&2; echo "job.sh: GPU still not usable after $try tries" >&2; exit 1; fi
        echo "job.sh: GPU not usable (try $try); retrying in 30 s" >&2
        sleep 30
    done
fi

# A requeued task (node failure, preemption; SLURM_RESTART_COUNT > 0) is started again from the top.
# For training, continue from the last checkpoint instead of overwriting the run from step 0.
if { [ "$kind" = sft ] || [ "$kind" = cpt ] || [ "$kind" = train_seq2seq ]; } && [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && compgen -G "$1/checkpoint-*" > /dev/null; then
    echo "job.sh: requeued (restart ${SLURM_RESTART_COUNT}); resuming from the last checkpoint" >&2
    kind=${kind}_resume
fi

case "$kind" in
    sft)        exec python -m hfmt.sft_translation --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    sft_resume) HFMT_SFT_RESUME=1 exec python -m hfmt.sft_translation --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    cpt)        exec python -m hfmt.cpt_monotext_bitext --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    cpt_resume) HFMT_SFT_RESUME=1 exec python -m hfmt.cpt_monotext_bitext --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    train_seq2seq)        exec python -m hfmt.train_seq2seq --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    train_seq2seq_resume) HFMT_SFT_RESUME=1 exec python -m hfmt.train_seq2seq --config-dir "$1" --config-name run_config hydra.run.dir="$1" ;;
    inf)        exec python -m hfmt.inf_translation --config-dir "$1" --config-name inf_config hydra.run.dir="$1" ;;
    merge)      exec python -m hfmt.merge_model "$1" ;;
    *)          echo "usage: bash egs/job.sh <sft|sft_resume|cpt|cpt_resume|train_seq2seq|train_seq2seq_resume|inf|merge> <folder>..." >&2; exit 1 ;;
esac
