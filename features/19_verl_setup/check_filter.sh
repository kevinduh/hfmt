#!/bin/bash
# The difficulty filter end to end (feature 19, group F). On a GPU node, from the repo root:
#   CHECKPOINT=<merged SFT model> bash features/19_verl_setup/check_filter.sh <new output folder on /expscratch>
# Scores mmtc fr-en twice, with two seeds, filters by the first, compares with the second, and trains 5 steps on the result.
# Read the lines starting with PASSED or FAILED. W&B is off. Writes dataset.{scores.check_a,scores.check_b,check}.* beside
# dataset.yaml; delete them afterwards.
out=$(realpath -m "$1")
if [ -z "$1" ] || [ -e "$out" ] || [ -z "$CHECKPOINT" ]; then sed -n 2,7p "$0" >&2; exit 1; fi
mkdir -p "$out"
export HF_HUB_OFFLINE=1
folder=rl_egs/mmtc/fr-en exp=rl_egs/mmtc/fr-en/rl_grpo_cometkiwi.yaml
common=(checkpoint="$CHECKPOINT" output_root="$out" wandb.enabled=false)
result() { if [ "$1" = 0 ]; then echo "PASSED $2"; else echo "FAILED $2"; fi; }
( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$out/memory.txt" ) & watcher=$!
trap 'kill $watcher' EXIT
PYTHONPATH=$PWD env/hfmt-verl-0.10/bin/python features/19_verl_setup/check_filter.py prompts $folder/dataset.base.parquet \
    "$CHECKPOINT" "Translate French to English" 2>&1 | grep -E "PASSED|FAILED|Error"
for name in a:42 b:43; do
    start=$SECONDS
    LOCAL=1 bash rl_egs/launch.sh score $exp "${common[@]}" score.name=check_${name%:*} score.seed=${name#*:} > "$out/${name%:*}.launch.log" 2>&1
    [ -f "$folder/dataset.scores.check_${name%:*}.parquet" ]; result $? "scoring $name, $((SECONDS - start)) s with start-up"
done
echo "most GPU memory in use while scoring: $(sort -n "$out/memory.txt" | tail -1) MiB"
sed -n '/part 1 of/p; /sources; /,$p' "$out/scores/check_a/rl_data.log"
bash rl_egs/launch.sh data $exp "${common[@]}" score.name=check_a filter=medium filter_name=check
env/hfmt-core-tfmr-5.18/bin/python features/19_verl_setup/check_filter.py seeds $folder/dataset.scores.check_{a,b}.parquet medium
LOCAL=1 bash rl_egs/launch.sh train $exp "${common[@]}" run_name=train train_parquet=dataset.check.parquet train.max_steps=5 \
    train.eval_steps=5 train.save_steps=5 > "$out/train.launch.log" 2>&1
[ -f "$out/train/model/training_info.yaml" ]; result $? "5 training steps on the filtered file"
grep -h "WARNING" "$out"/*.launch.log
