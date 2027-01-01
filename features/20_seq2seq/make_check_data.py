"""Group D/E of features/20_seq2seq/todo.md: a made-up German-English data set and the check experiments.

    python features/20_seq2seq/make_check_data.py <folder>

Writes <folder>/data/{train,dev,test}.{de,en} (200 made-up pairs; dev and test = the training pairs, so a model that
learned them scores 100), <folder>/dataset.yaml (absolute paths) and one experiment yaml per check. Made-up text only;
MARKER is a made-up word in some pairs, for the W&B check (it must never appear in a wandb/ folder).
"""

import os
import sys

MARKER = "Quarvendel"
SUBJECTS = [("Der Hund", "The dog"), ("Die Katze", "The cat"), ("Der Lehrer", "The teacher"), ("Das Kind", "The child"),
            (f"Der {MARKER}", f"The {MARKER}")]
VERBS = [("schläft", "sleeps"), ("läuft", "runs"), ("lacht", "laughs"), ("wartet", "waits"), ("singt", "sings")]
PLACES = [("im Garten", "in the garden"), ("zu Hause", "at home"), ("in der Schule", "at school"),
          ("am Fluss", "by the river"), ("im Park", "in the park"), ("in der Küche", "in the kitchen"),
          ("auf dem Dach", "on the roof"), ("im Wald", "in the forest")]
PAIRS = [(f"{s} {v} {p}.", f"{se} {ve} {pe}.") for s, se in SUBJECTS for v, ve in VERBS for p, pe in PLACES]

HEAD = "defaults:\n  - config\n  - dataset\n  - seq2seq: default\n"
EXPERIMENTS = {
    # from scratch: must learn the 200 pairs (dev BLEU 100)
    "seq2seq_marian_scratch": HEAD + """  - override peft: full_finetune
  - override train: seq2seq_scratch
  - _self_
run_name: seq2seq_marian_scratch
checkpoint: Helsinki-NLP/opus-mt-de-en
seq2seq:
  init: scratch
train:
  max_steps: 1500
  warmup_steps: 100
  train_batch_size: 32
  eval_steps: 250
  logging_steps: 50
wandb:
  enabled: false
""",
    "seq2seq_nllb_finetune": HEAD + """  - override peft: full_finetune
  - override train: seq2seq_finetune
  - _self_
run_name: seq2seq_nllb_finetune
checkpoint: facebook/nllb-200-distilled-600M
seq2seq:
  src_lang: deu_Latn
  tgt_lang: eng_Latn
train:
  max_steps: 200
  warmup_steps: 20
  eval_steps: 50
  logging_steps: 10
wandb:
  enabled: false
""",
    "seq2seq_m2m100_lora": HEAD + """  - override peft: lora_default
  - override train: seq2seq_finetune
  - _self_
run_name: seq2seq_m2m100_lora
checkpoint: facebook/m2m100_418M
seq2seq:
  src_lang: de
  tgt_lang: en
train:
  learning_rate: 5e-4
  max_steps: 200
  warmup_steps: 20
  eval_steps: 50
  logging_steps: 10
wandb:
  enabled: false
""",
}


def main(folder):
    data = os.path.join(folder, "data")
    os.makedirs(data, exist_ok=True)
    for split in ("train", "dev", "test"):
        for side, lang in ((0, "de"), (1, "en")):
            with open(os.path.join(data, f"{split}.{lang}"), "w") as f:
                f.write("\n".join(p[side] for p in PAIRS) + "\n")
    with open(os.path.join(folder, "dataset.yaml"), "w") as f:
        f.write("# Made-up German-English pairs for the 20_seq2seq checks (dev and test = train).\ndata:\n")
        for split in ("train", "dev"):
            f.write(f"  {split}:\n    src: [{data}/{split}.de]\n    trg: [{data}/{split}.en]\n")
        f.write(f"  test:\n    src: [{data}/test.de]\n    trg: [{data}/test.en]\n")
    for name, text in EXPERIMENTS.items():
        with open(os.path.join(folder, f"{name}.yaml"), "w") as f:
            f.write(f"# This experiment is a 20_seq2seq check on made-up data.\n{text}")
    print(f"{len(PAIRS)} pairs, {len(EXPERIMENTS)} experiments in {folder}")


if __name__ == "__main__":
    main(sys.argv[1])
