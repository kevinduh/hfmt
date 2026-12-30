#!/bin/bash
# 5 steps each of Dr. GRPO and DAPO on mmtc fr-en (feature 19, group G). On a GPU node, from the repo root:
#   bash features/19_verl_setup/check_algos.sh <new output folder on /expscratch> <SFT checkpoint> <checkpoint after RL>
# Dr. GRPO starts from the first, DAPO from the second, whose samples vary little, so that it has sources to replace.
# Read the lines starting with PASSED or FAILED. W&B is off.
out=$(realpath -m "$1")
if [ -z "$3" ] || [ -e "$out" ]; then echo "usage: $0 <output folder that doesn't exist yet> <checkpoint> <checkpoint>" >&2; exit 1; fi
mkdir -p "$out"
export HF_HUB_OFFLINE=1
launch() {   # launch <algo> <checkpoint>
    LOCAL=1 bash rl_egs/launch.sh train rl_egs/mmtc/fr-en/rl_grpo.yaml algo="$1" run_name="$1" checkpoint="$2" output_root="$out" \
        wandb.enabled=false train.max_steps=5 train.eval_steps=5 train.save_steps=5 > "$out/$1.launch.log" 2>&1
    if [ -f "$out/$1/model/training_info.yaml" ]; then echo "PASSED $1: the run finished with model/"; else echo "FAILED $1"; fi
}
launch drgrpo "$2"
launch dapo "$3"
env/hfmt-core-tfmr-5.18/bin/python - "$out" <<'PY'
import json, sys
for name in ("drgrpo", "dapo"):
    print(f"== {name}")
    for line in open(f"{sys.argv[1]}/{name}/metrics-1.jsonl"):
        entry = json.loads(line)
        print(" ", entry["step"], {k: round(v, 5) for k, v in entry["data"].items() if k in (
            "actor/grad_norm", "actor/entropy", "actor/pg_loss", "actor/pg_clipfrac", "critic/rewards/mean", "critic/advantages/max",
            "timing_s/step", "timing_s/gen", "actor/perf/max_memory_reserved_gb") or "filter_groups" in k})
PY
