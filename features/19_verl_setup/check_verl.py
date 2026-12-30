"""Helpers of check_verl.sh, the smoke test of verl on our grid (feature 19, group A). Made-up sentences only.

    python check_verl.py data <folder>                    # train.parquet and dev.parquet in verl's format
    python check_verl.py two_processes                    # can two processes use the GPU at the same time?
    python check_verl.py report <metrics.jsonl>           # training metrics of one run (exit 1 if incomplete or collapsed)
    python check_verl.py search <folder>                  # is any marker word in the W&B files? (exit 0 yes, 1 no, 2 no files)
    python check_verl.py export <base> <exported> <full|lora>   # does the exported model load, and did the right weights change?

verl itself loads two things from this file: compute_score (the reward) and PrintingCallback.
"""

import json
import os
import sys

STEPS = 5
# Words that occur nowhere else. Finding one in the W&B files means that text was captured.
MARKER_DATA = "zanzibarquux"      # in every source and reference; also printed by the reward processes
MARKER_PRINT = "wobblefrotz"      # printed by the process that calls wandb.init, so console capture would take it
MARKERS = (MARKER_DATA, MARKER_PRINT)
TARGET_MODULES = ("q_proj", "v_proj")     # the LoRA run's target modules, as in check_verl.sh


# ---- loaded by verl ----

def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """The reward: sentence chrF (0 to 1) against the reference. Prints text on purpose, for the W&B check."""
    from sacrebleu import sentence_chrf
    print(f"reward: {ground_truth}", flush=True)
    return sentence_chrf(solution_str, [ground_truth]).score / 100


class PrintingCallback:
    """A checkpoint callback, which verl runs in the process that called wandb.init. It only prints a marker."""

    def __init__(self, config=None):
        pass

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        print(f"callback: step {global_step} {MARKER_PRINT}", flush=True)


# ---- commands ----

def data(folder):
    import pandas as pd
    animals = [("chat", "cat"), ("chien", "dog"), ("cheval", "horse"), ("lapin", "rabbit")]
    verbs = [("dort", "sleeps"), ("mange", "eats"), ("attend", "waits"), ("joue", "plays")]
    places = [("dans le jardin", "in the garden"), ("sur la route", "on the road"),
              ("dans la cuisine", "in the kitchen"), ("sous la table", "under the table")]
    pairs = [(f"Le {a} {MARKER_DATA} {v} {p} .", f"The {ea} {MARKER_DATA} {ev} {ep} .")
             for a, ea in animals for v, ev in verbs for p, ep in places]
    rows = [{"data_source": "made_up", "prompt": [{"role": "user", "content": f"Translate French to English\n{src}"}],
             "reward_model": {"style": "rule", "ground_truth": trg}, "extra_info": {"index": i}}
            for i, (src, trg) in enumerate(pairs)]
    dev = rows[::8]
    train = [r for r in rows if r not in dev]
    os.makedirs(folder, exist_ok=True)
    pd.DataFrame(train).to_parquet(os.path.join(folder, "train.parquet"))
    pd.DataFrame(dev).to_parquet(os.path.join(folder, "dev.parquet"))
    print(f"data: {len(train)} training rows, {len(dev)} dev rows")


def _use_gpu(barrier):
    """Hold a GPU context until the other process has one too."""
    import torch
    x = torch.ones(256, 256, device="cuda")
    barrier.wait(timeout=90)
    assert (x @ x)[0, 0].item() == 256


def two_processes():
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    procs = [ctx.Process(target=_use_gpu, args=(barrier,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(150)
        if p.is_alive():
            p.kill()
            p.join()
    codes = [p.exitcode for p in procs]
    print(f"two_processes: exit codes {codes}")
    sys.exit(0 if codes == [0, 0] else 1)


def report(path):
    steps = {}
    with open(path) as f:
        for line in f:
            entry = json.loads(line)
            steps.setdefault(entry["step"], {}).update(entry["data"])
    trained = sorted(s for s in steps if s > 0 and any(k.startswith("actor/") for k in steps[s]))
    print(f"report: trained steps {trained}")
    for name in ("training/rollout_probs_diff_mean", "training/rollout_probs_diff_max",
                 "training/rollout_actor_probs_pearson_corr", "actor/grad_norm", "actor/ppo_kl", "critic/score/mean",
                 "response_length/mean", "timing_s/step", "timing_s/gen", "timing_s/update_weights",
                 "timing_s/save_checkpoint", "actor/perf/max_memory_allocated_gb"):
        values = [steps[s].get(name) for s in trained]
        if any(v is not None for v in values):
            print(f"  {name}: {[v if v is None else round(float(v), 4) for v in values]}")
    for s in sorted(steps):
        for k, v in steps[s].items():
            if k.startswith("val-core/"):
                print(f"  step {s} {k}: {float(v):.4f}")
    if trained != list(range(1, STEPS + 1)):
        sys.exit(f"report: expected steps 1 to {STEPS}")
    # Job 1501830: a too high learning rate left a model that ends every answer at once, and all 5 steps still "ran".
    first, last = steps[1], steps[STEPS]
    if last["response_length/mean"] < 2 or last["critic/score/mean"] < 0.5 * first["critic/score/mean"]:
        sys.exit("report: the model collapsed (empty answers, or less than half of the first step's reward)")


def search(folder):
    files = [os.path.join(d, name) for d, _, names in os.walk(folder) for name in names]
    if not any(f.endswith(".wandb") for f in files):
        print(f"search: no W&B run in {folder}")
        sys.exit(2)
    hits = []
    for path in files:
        with open(path, "rb") as f:
            content = f.read()
        hits += [f"{os.path.relpath(path, folder)}: {m}" for m in MARKERS if m.encode() in content]
    print(f"search: {len(files)} files, marker words found in: {hits or 'none'}")
    sys.exit(0 if hits else 1)


def export(base_path, exported_path, mode):
    """On the CPU, in the core environment: the exported model loads completely, generates, and differs from the base
    in the weights that were trained and in no others."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.bfloat16)
    model, info = AutoModelForCausalLM.from_pretrained(exported_path, dtype=torch.bfloat16, output_loading_info=True)
    problems = {k: list(v)[:5] for k, v in info.items() if v}
    a, b = base.state_dict(), model.state_dict()
    if a.keys() != b.keys():
        sys.exit(f"export: weight names differ from the base model's: {sorted(a.keys() ^ b.keys())[:5]}")
    changed = [n for n in a if not torch.equal(a[n], b[n])]
    print(f"export {mode}: {len(changed)} of {len(a)} weights differ from the base; loading problems: {problems or 'none'}")

    tokenizer = AutoTokenizer.from_pretrained(exported_path)
    chat = [{"role": "user", "content": "Translate French to English\nLe chat dort ."}]
    inputs = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                           enable_thinking=False)
    output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    print("export: generates:", repr(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)))

    if problems or not changed:
        sys.exit("export: the weights didn't load completely, or training changed nothing")
    if mode == "lora":
        wrong = [n for n in changed if n.split(".")[-2] not in TARGET_MODULES]
        expected = [n for n in a if n.split(".")[-2] in TARGET_MODULES and n.endswith(".weight")]
        if wrong or len(changed) != len(expected):
            sys.exit(f"export: expected the {len(expected)} weights of {TARGET_MODULES} to change; others: {wrong[:5]}")


if __name__ == "__main__":
    commands = {f.__name__: f for f in (data, two_processes, report, search, export)}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
