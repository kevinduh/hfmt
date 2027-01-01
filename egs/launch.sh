#!/bin/bash
# Launch SFT, CPT or seq2seq training, inference or an adapter merge from a login node (features 08-12, 16, 20).
#
#   bash egs/launch.sh <sft|cpt|train_seq2seq|inf|merge> <yaml> [overrides...]
#
# How it works: hfmt/grid.py checks the yaml + overrides and writes each job's folder (and saved
# config), then prints the job folders and sbatch options; this script submits them as one Slurm
# array of egs/job.sh <kind> and returns. Resources come from the config's slurm: block
# (e.g. slurm.gres=gpu:l40s:1). LOCAL=1 runs the jobs here, one after another, instead;
# DRYRUN=1 prints the sbatch command without submitting.
#
# sft: train, one job per grid point -> <output_root>/<run_name>[-<idx>]/ (output_root defaults
# to <experiment folder>/outputs)
#   bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml                 # 1 job
#   bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.sweep.yaml           # its full grid
#   bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml peft.lora.r=8,16       # comma list -> grid
#
# sft on a run folder's run_config.yaml: resume a run cancelled midway (time limit, OOM, scancel)
# from its last checkpoint, in the same folder with the same config; only slurm.* may change.
# To change a run, launch its experiment yaml with overrides and a new run_name instead.
#   bash egs/launch.sh sft <run folder>/run_config.yaml [slurm.* overrides]   # e.g. slurm.gres=gpu:h100:1
#
# cpt: continued pre-training (hfmt/cpt_monotext_bitext.py) of a CPT experiment, i.e. one with a
# `- cpt: <option>` default; folders, grids and resume as for sft. The SFT-only train keys are set to
# CPT's values before saving (printed). sft refuses a CPT experiment, and cpt an SFT one.
#   bash egs/launch.sh cpt egs/synlrl/tuk-eng/cpt_lora.yaml                          # 1 job
#   bash egs/launch.sh cpt <run folder>/run_config.yaml [slurm.* overrides]           # resume
#
# train_seq2seq: train an encoder-decoder checkpoint (Marian, M2M100, NLLB; hfmt/train_seq2seq.py) of an experiment
# with a `- seq2seq: <option>` default, from its weights or from scratch (seq2seq.init); folders, grids, resume, inf
# and merge as for sft. sft and cpt refuse a seq2seq experiment, and train_seq2seq an SFT or CPT one.
#   bash egs/launch.sh train_seq2seq egs/tedtalks/de-en/seq2seq_nllb_finetune.yaml           # 1 job
#   bash egs/launch.sh train_seq2seq <run folder>/run_config.yaml [slurm.* overrides]         # resume
#
# inf: decode the test sets with one model per call -> test<i>.pred.trg per test file, scores.json
#   bash egs/launch.sh inf <run folder>/run_config.yaml [overrides]     # the run's trained model/
#       -> <run folder>/inf/<inf_name>/ (run_config.yaml is never changed)
#   bash egs/launch.sh inf egs/mmtc/fr-en/sft_lora.yaml peft=lora_default   # the checkpoint as
#       downloaded (zero-shot; the peft option sets the precision: lora_default = bf16)
#       -> <output_root>/<run_name>/base_ckpt_inf/<inf_name>/
#   overrides e.g. decode.num_beams=5 inf_name=beam5, or other test sets (null = no reference):
#       'data.test.src=[/path/x.fr,/path/y.fr]' 'data.test.trg=[/path/x.en,null]' inf_name=xy
#   a whole sweep: for rc in egs/mmtc/fr-en/outputs/sft_lora_sweep-*/run_config.yaml; do
#                      bash egs/launch.sh inf $rc; sleep 3; done
#       (sleep: separate submissions that start in the same second race for GPUs; see egs/job.sh)
#
# merge: fold a lora/qlora run's model/ into its base -> <run folder>/model_merged/ (full bf16
# weights, tokenizer, merge_info.yaml), usable as `checkpoint:` in another experiment (a second
# SFT round) or decoded zero-shot with `launch.sh inf <experiment>.yaml`
#   bash egs/launch.sh merge <run folder>/run_config.yaml [slurm.* overrides]
#
# Environment: jobs run in the config's `env` (default in conf/config.yaml; e.g. env=hfmt-core-tfmr-5.8), which
# is saved with the config, so resume and merge use the run's own; inf does too unless env= is given.
#
# Machine-specific settings (HFMT_DATA_ROOT) come from the yaml folder's untracked local_setting.sh
# (copy local_setting.sh.example). Saved configs hold resolved paths, so jobs don't need it.
set -eo pipefail

# 1. Arguments: the kind, then the yaml (relative to the current dir or the repo root, or absolute).
usage="usage: bash egs/launch.sh <sft|cpt|train_seq2seq|inf|merge> <yaml> [overrides...]"
kind=$1
case "$kind" in sft|cpt|train_seq2seq|inf|merge) ;; *) echo "$usage" >&2; exit 1 ;; esac
shift
export HFMT_ROOT=${HFMT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
if [ -f "$1" ]; then yaml=$(realpath "$1")
elif [ -n "$1" ] && [ -f "${HFMT_ROOT}/$1" ]; then yaml=$(realpath "${HFMT_ROOT}/$1")
else
    echo "$usage  (not found: '$1')" >&2
    exit 1
fi
shift

# 2. Machine-specific settings from the yaml's folder. An experiment folder has local_setting.sh;
#    a run folder doesn't and needs none. Unset first so a value left in your shell can't point
#    this experiment at another folder's data.
unset HFMT_DATA_ROOT
if [ -f "$(dirname "$yaml")/local_setting.sh" ]; then source "$(dirname "$yaml")/local_setting.sh"; fi

# 3. Environment for grid.py; run from the repo root. It is fixed, since the config isn't read yet and
#    grid.py only needs Hydra. The jobs use the config's `env`, which egs/job.sh activates.
export HFMT_ENV=hfmt-core-tfmr-5.18
source "${HFMT_ROOT}/install/path.sh"
export PYTHONPATH="${HFMT_ROOT}"
cd "${HFMT_ROOT}"

# 4. grid.py checks everything and writes the job folders, then prints bash that sets
#    JOBS=(job folders) and SBATCH_ARGS=(sbatch options); see its docstring. Any problem exits here,
#    before anything is submitted. For a resume it also sets KIND=<kind>_resume (the job.sh kind).
if [ "$kind" = sft ]; then grid_args=("$yaml"); else grid_args=("--$kind" "$yaml"); fi
grid=$(python -m hfmt.grid "${grid_args[@]}" "$@")
KIND=$kind
eval "$grid"

# 5. Run the jobs: egs/job.sh <KIND> <all job folders>; job i (array task i) works on JOBS[i].
#    LOCAL=1 appends to the job's local log, so a resumed job keeps the earlier attempt's log.
job=(egs/job.sh "$KIND")
if [ -n "${LOCAL}" ]; then
    for i in "${!JOBS[@]}"; do
        echo "job $i: ${JOBS[$i]}" >&2
        log="${JOBS[$i]}/local.log"; [ "$kind" = merge ] && log="${JOBS[$i]}/merge-local.log"
        SLURM_ARRAY_TASK_ID=$i bash "${job[@]}" "${JOBS[@]}" >> "$log" 2>&1 \
            || echo "job $i failed (see $log)" >&2
    done
elif [ -n "${DRYRUN}" ]; then
    echo sbatch "${SBATCH_ARGS[@]}" "${job[@]}" "${JOBS[@]}"
else
    sbatch "${SBATCH_ARGS[@]}" "${job[@]}" "${JOBS[@]}"
fi
