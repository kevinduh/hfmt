#!/bin/bash
# RL runs with CometKiwi as a third process on the GPU (feature 19, group E). On a GPU node, from the repo root:
#   bash features/19_verl_setup/check_comet_runs.sh <new output folder on /expscratch>
#   mixed: BLEU + CometKiwi, Qwen3-0.6B, made-up sentences, a third of them without a reference
#   noref: CometKiwi only, the same without any reference, best step by CometKiwi
#   real:  the example experiment rl_grpo_cometkiwi.yaml for 5 steps from CHECKPOINT (its samples stay in <folder>/real/samples)
# Read the lines starting with PASSED or FAILED. W&B is off.
out=$(realpath -m "$1")
if [ -z "$1" ] || [ -e "$out" ]; then echo "usage: $0 <output folder that doesn't exist yet>" >&2; exit 1; fi
mkdir -p "$out"
export HF_HUB_OFFLINE=1
exp=rl_egs/mmtc/fr-en/rl_grpo_cometkiwi.yaml
result() { if [ "$1" = 0 ]; then echo "PASSED $2"; else echo "FAILED $2"; fi; }
PYTHONPATH=$PWD env/hfmt-core-tfmr-5.18/bin/python - "$out" <<'PY'
import sys
from hfmt.rl_data import write_parquet
out = sys.argv[1]
def rows(n, start, every):          # every: this many-th row has no reference; 0 = none has one
    return [{"source": f"Le chat numéro {i} dort dans le jardin .", "file": 0, "line": i + 1,
             "reference": f"The cat number {i} sleeps in the garden ." if every and i % every else None}
            for i in range(start, start + n)]
for name, every in (("mixed", 3), ("noref", 0)):
    write_parquet(rows(64, 0, every), f"{out}/{name}.parquet", {})
    write_parquet(rows(24, 100, every), f"{out}/{name}.dev.parquet", {})
PY
( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$out/memory.txt" ) & watcher=$!
trap 'kill $watcher' EXIT
launch() {   # launch <name> <overrides...>
    local name=$1; shift
    LOCAL=1 bash rl_egs/launch.sh train $exp run_name="$name" output_root="$out" wandb.enabled=false train.max_steps=5 \
        train.eval_steps=5 train.save_steps=5 "$@" > "$out/$name.launch.log" 2>&1
    [ -f "$out/$name/model/training_info.yaml" ]; result $? "$name: the run finished with model/"
    grep -q "stopping: .* scored" "$out/$name/server_comet.log"; result $? "$name: the COMET server was used and stopped"
    if pgrep -u "$USER" -f "$TMPDIR/score.*sock" > /dev/null; then result 1 "$name: no server is left"; else result 0 "$name: no server is left"; fi
    echo "$name: most GPU memory in use so far: $(sort -n "$out/memory.txt" | tail -1) MiB"
}
small="checkpoint=Qwen/Qwen3-0.6B train.sources_per_step=32 train.sources_per_update=8 rollout.max_new_tokens=64"
launch mixed $small train_parquet="$out/mixed.parquet" dev_parquet="$out/mixed.dev.parquet"
launch noref $small train_parquet="$out/noref.parquet" dev_parquet="$out/noref.dev.parquet" reward=cometkiwi train.metric_for_best_model=cometkiwi
sed "s#^wandb:#verl:\n  trainer:\n    rollout_data_dir: $out/real/samples\n\nwandb:#" $exp > rl_egs/mmtc/fr-en/rl_check_tmp.yaml
exp=rl_egs/mmtc/fr-en/rl_check_tmp.yaml
launch real checkpoint="${CHECKPOINT:-Qwen/Qwen3-0.6B}"
rm -f "$exp"
PYTHONPATH=$PWD env/hfmt-core-tfmr-5.18/bin/python - "$out" <<'PY'
import glob, json, statistics as st, sys
out = sys.argv[1]
for name in ("mixed", "noref", "real"):
    print(f"== {name}")
    for line in open(f"{out}/{name}/dev_scores.jsonl"):
        e = json.loads(line)
        print("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in e.items()))
    steps = [json.loads(line)["data"] for line in open(f"{out}/{name}/metrics-1.jsonl")][1:]
    for key in ("timing_s/step", "timing_s/gen", "critic/rewards/mean"):
        print(f"  {key}: {[round(s[key], 2) for s in steps]}")
PY
env/hfmt-core-tfmr-5.18/bin/python features/19_verl_setup/check_scores.py spread "$out/real/samples" \
    rl_egs/mmtc/fr-en/dataset.base.parquet "Translate French to English"
