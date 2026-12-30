"""Checks of RL run folders for group D (feature 19_verl_setup). Prints numbers only, never text of the dataset.

    python3 features/19_verl_setup/check_run.py <run folder>...

For each run: its attempts, the dev scores per step, the checkpoints there now, how well vLLM's and the trainer's
probabilities agree, and (once decoded with inf_name=dev) the dev BLEU of model/ against the best step's.
"""

import glob
import json
import os
import re
import sys


def rows(path):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.endswith("\n")]


def check(run):
    print(f"\n== {run}")
    results = []
    paths = sorted(glob.glob(f"{run}/metrics-*.jsonl"), key=lambda p: int(re.search(r"metrics-(\d+)", p).group(1)))
    attempts = [(os.path.basename(p), rows(p)) for p in paths]
    previous = None
    for name, entries in attempts:
        steps = [e["step"] for e in entries]
        print(f"{name}: steps {steps[0]} to {steps[-1]}" if steps else f"{name}: no step yet")
        if steps and previous is not None:
            results.append((0 < steps[0] <= previous, f"{name} continues at step {steps[0]} (the one before ended at {previous})"))
        previous = steps[-1] if steps else previous

    scores = {e["step"]: e for e in rows(f"{run}/dev_scores.jsonl")}
    for step, e in sorted(scores.items()):
        print(f"  step {step:5d}  " + "  ".join(f"{k} {e[k]:.3f}" for k in ("sp_bleu", "chrf", "reward") if k in e))

    entries = [e["data"] for _, part in attempts for e in part]
    for key in ("training/rollout_probs_diff_mean", "training/rollout_probs_diff_max", "training/rollout_actor_probs_pearson_corr"):
        values = [e[key] for e in entries if e.get(key) is not None]
        if values:
            print(f"  {key}: first {values[0]:.4f}, last {values[-1]:.4f}, largest {max(values):.4f}, smallest {min(values):.4f}")

    checkpoints = sorted(os.path.basename(p) for p in glob.glob(f"{run}/checkpoints/global_step_*"))
    print(f"  checkpoints now: {checkpoints or 'none'}")
    results.append((len(checkpoints) <= 2, "at most two checkpoints"))
    info_path = f"{run}/model/training_info.yaml"
    if not os.path.isfile(info_path):
        print("  no model/ yet")
    else:
        info = dict(line.strip().split(": ", 1) for line in open(info_path) if ": " in line and not line.startswith(" "))
        step = int(info["model_global_step"])
        print(f"  model/ is step {step} by dev {info['metric_for_best_model']}")
        decoded = f"{run}/base_ckpt_inf/dev/scores.json"
        if os.path.isfile(decoded):
            bleu = json.load(open(decoded))["test1"]["sp_bleu"]
            results.append((abs(bleu - scores[step]["sp_bleu"]) <= 1.0,
                            f"dev BLEU of model/ decoded by hfmt {bleu:.2f}, by verl at step {step} {scores[step]['sp_bleu']:.2f}"))
    for good, text in results:
        print(f"  {'OK  ' if good else 'FAIL'} {text}")
    return all(good for good, _ in results)


if __name__ == "__main__":
    sys.exit(0 if all([check(run.rstrip("/")) for run in sys.argv[1:]]) else 1)
