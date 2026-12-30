#!/bin/bash
# Two short RL runs of Qwen3-0.6B through rl_egs/launch.sh, on made-up sentences, W&B offline (feature 19, group D):
#   control: W&B on (offline); must finish with model/, and none of the made-up text may be in W&B's files
#   failing: the same, but the reward raises an error for one training source; the run must stop and leave no model/
# On a GPU node, from the repo root:  bash features/19_verl_setup/check_trainer.sh <new output folder on /expscratch>
# Read the lines starting with PASSED or FAILED.
out=$(realpath -m "$1")
if [ -z "$1" ] || [ -e "$out" ]; then echo "usage: $0 <output folder that doesn't exist yet>" >&2; exit 1; fi
mkdir -p "$out"
export WANDB_MODE=offline HF_HUB_OFFLINE=1
word=zanzibarquux
result() { if [ "$1" = 0 ]; then echo "PASSED $2"; else echo "FAILED $2"; fi; }

cat > "$out/reward.py" <<PY
def reward(source, hypothesis, reference):
    if "explose" in source:
        raise ValueError("made-up failure")
    return min(len(hypothesis), 60) / 60
PY
echo "export HFMT_DATA_ROOT=$out" > "$out/local_setting.sh"
cp rl_egs/mmtc/fr-en/dataset.yaml "$out/"
{ cat rl_egs/mmtc/fr-en/rl_grpo.yaml; printf 'reward:\n  terms:\n    %s: 1.0\n' "$out/reward.py:reward"; } > "$out/test.yaml"
PYTHONPATH=$PWD env/hfmt-core-tfmr-5.18/bin/python - "$out" "$word" <<'PY'
import sys
from hfmt.rl_data import write_parquet
out, word = sys.argv[1:]
def rows(n, start, extra=()):
    texts = [(f"Le chat {word} numéro {i} dort dans le jardin .", f"The cat {word} number {i} sleeps in the garden .")
             for i in range(start, start + n)] + list(extra)
    return [{"source": s, "reference": r, "file": 0, "line": i} for i, (s, r) in enumerate(texts, 1)]
write_parquet(rows(32, 0), f"{out}/control.parquet", {})
write_parquet(rows(31, 0, [("Le chat explose .", "The cat explodes .")]), f"{out}/failing.parquet", {})
write_parquet(rows(16, 100), f"{out}/dev.parquet", {})
PY

for name in control failing; do
    LOCAL=1 bash rl_egs/launch.sh train "$out/test.yaml" run_name=$name output_root="$out" checkpoint=Qwen/Qwen3-0.6B \
        train_parquet="$out/$name.parquet" dev_parquet="$out/dev.parquet" wandb.enabled=true \
        train.max_steps=4 train.eval_steps=2 train.save_steps=2 train.sources_per_step=16 train.sources_per_update=8 \
        rollout.max_new_tokens=64 > "$out/$name.launch.log" 2>&1
done

run=$out/control
[ -f "$run/model/training_info.yaml" ] && [ -f "$run/decode.yaml" ] && [ ! -e "$run/checkpoints" ]
result $? "control: the run finished with model/ and decode.yaml, and its checkpoints are gone"
[ "$(wc -l < "$run/dev_scores.jsonl")" = 3 ] && [ "$(grep -c '"rows": 16' "$run/dev_scores.jsonl")" = 3 ]
result $? "control: three evaluations of all 16 dev sentences"
grep -rqa "sp_bleu" "$run"/wandb/; result $? "control: W&B's files hold the dev scores"
! grep -rqa "$word" "$run"/wandb/; result $? "control: W&B's files hold none of the made-up text"
grep -qa "$word" "$run"/dev/0.jsonl; result $? "control: the search finds that text where it should be (dev/0.jsonl)"

run=$out/failing
grep -q "source(s) failed (train)" "$run/local.log"; result $? "failing: the run stopped because of the failed source"
grep -q "made-up failure" "$run/local.log"; result $? "failing: the log has the reason"
[ -d "$run" ] && [ ! -e "$run/model" ]; result $? "failing: no model/"
