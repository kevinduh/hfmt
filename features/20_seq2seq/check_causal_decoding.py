"""Group C control (plan R2): does the seq2seq branch in mt_model leave decoder-only decoding unchanged?

    PYTHONPATH=<code> python features/20_seq2seq/check_causal_decoding.py <output folder>

Run once with the code before the change (an export of HEAD) and once with the working tree; test1.pred.trg and
scores.json must be byte-identical. Qwen2.5-0.5B-Instruct, bf16 (peft.mode lora, no adapter), greedy, made-up sentences.
"""
import os
import sys

from omegaconf import OmegaConf

from hfmt.mt_model import decode_test_sets, load_base_model, load_tokenizer

SOURCES = ["La maison est très vieille.", "Ma sœur boit du café chaque matin.", "Le train pour Berlin a dix minutes de retard.",
           "Nous allons au parc ce week-end.", "Peux-tu me donner le livre, s'il te plaît ?", "Il pleut depuis ce matin.",
           "Le chat dort sur le canapé.", "Nous avons mangé une pizza hier soir."]
REFS = ["The house is very old.", "My sister drinks coffee every morning.", "The train to Berlin is ten minutes late.",
        "We are going to the park this weekend.", "Can you give me the book, please?", "It has been raining since this morning.",
        "The cat is sleeping on the sofa.", "We ate a pizza last night."]

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "t.fr"), "w").write("\n".join(SOURCES) + "\n")
open(os.path.join(out, "t.en"), "w").write("\n".join(REFS) + "\n")
cfg = OmegaConf.create({"checkpoint": "Qwen/Qwen2.5-0.5B-Instruct", "instruction": "Translate French to English",
                        "peft": {"mode": "lora"},
                        "decode": {"max_length": 1024, "max_new_tokens": 64, "num_beams": 1, "do_sample": False, "batch_size": 4},
                        "data": {"test": {"src": [os.path.join(out, "t.fr")], "trg": [os.path.join(out, "t.en")]}}})
model, _ = load_base_model(cfg, "cuda")
model.eval()
print(decode_test_sets(cfg, load_tokenizer(cfg.checkpoint), model, out, "cuda"))
