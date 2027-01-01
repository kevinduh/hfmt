"""Group A of features/20_seq2seq/todo.md: do opus-mt, M2M100 and NLLB work in transformers 5.18 as the plan assumes?

    python features/20_seq2seq/check_checkpoints.py <marian|m2m100|nllb> <output folder>

Not product code. Made-up sentences only; nothing goes to W&B (report_to="none"). Run on a GPU node. Prints one
"PASS"/"FAIL"/"INFO" line per check and writes <output folder>/<name>/results.json (numbers, ids and the made-up
outputs). The trained models are saved under <output folder>/<name>/ and can be deleted afterwards.
"""

import json
import math
import os
import sys
import time

os.environ["WANDB_MODE"] = "disabled"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch  # noqa: E402
from transformers import (AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,  # noqa: E402
                          Trainer, TrainingArguments, set_seed)

CHECKPOINTS = {
    # name: (checkpoint, src_lang, tgt_lang, control target language, language token format)
    "marian": ("Helsinki-NLP/opus-mt-de-en", None, None, None, None),
    "m2m100": ("facebook/m2m100_418M", "de", "en", "fr", "__{}__"),
    "nllb": ("facebook/nllb-200-distilled-600M", "deu_Latn", "eng_Latn", "fra_Latn", "{}"),
}

# Made-up German sentences for zero-shot decoding.
ZERO_SHOT = ["Das Haus ist sehr alt.", "Meine Schwester trinkt jeden Morgen Kaffee.",
             "Der Zug nach Berlin hat zehn Minuten Verspätung.", "Wir gehen am Wochenende in den Park.",
             "Kannst du mir bitte das Buch geben?"]

# 64 made-up training pairs: subject x verb x place.
SUBJECTS = [("Der Hund", "The dog"), ("Die Katze", "The cat"), ("Der Lehrer", "The teacher"), ("Das Kind", "The child")]
VERBS = [("schläft", "sleeps"), ("läuft", "runs"), ("lacht", "laughs"), ("wartet", "waits")]
PLACES = [("im Garten", "in the garden"), ("zu Hause", "at home"), ("in der Schule", "at school"),
          ("am Fluss", "by the river")]
PAIRS = [(f"{s} {v} {p}.", f"{se} {ve} {pe}.") for s, se in SUBJECTS for v, ve in VERBS for p, pe in PLACES]

RESULTS = {}


def report(status, what, value=None):
    print(f"{status} {what}" + ("" if value is None else f": {value}"), flush=True)
    RESULTS.setdefault("checks", []).append({"status": status, "what": what, "value": value})


def lang_id(tok, fmt, lang):
    return tok.convert_tokens_to_ids(fmt.format(lang))


def translate(model, tok, sources, forced_bos=None, num_beams=1):
    """Greedy or beam decoding; returns (texts, the generated id lists)."""
    enc = tok(sources, return_tensors="pt", padding=True).to(model.device)
    kwargs = {"max_new_tokens": 64, "num_beams": num_beams, "do_sample": False}
    if forced_bos is not None:
        kwargs["forced_bos_token_id"] = forced_bos
    with torch.no_grad():
        out = model.generate(**enc, **kwargs)
    return tok.batch_decode(out, skip_special_tokens=True), out.tolist()


def loss_on(model, tok, pairs):
    enc = tok([s for s, _ in pairs], text_target=[t for _, t in pairs], return_tensors="pt", padding=True)
    enc["labels"][enc["labels"] == tok.pad_token_id] = -100
    model.eval()
    with torch.no_grad():
        return float(model(**enc.to(model.device)).loss)


def train(model, tok, outdir, lr, steps=200):
    """``steps`` updates on PAIRS with the Trainer, as train_seq2seq.py will run it. Returns the logged losses."""
    from datasets import Dataset
    data = Dataset.from_dict({"src": [s for s, _ in PAIRS], "trg": [t for _, t in PAIRS]})
    data = data.map(lambda b: tok(b["src"], text_target=b["trg"], truncation=True, max_length=64), batched=True,
                    remove_columns=["src", "trg"])
    args = TrainingArguments(output_dir=outdir, max_steps=steps, per_device_train_batch_size=16, learning_rate=lr,
                             lr_scheduler_type="constant_with_warmup", warmup_steps=20, logging_steps=20,
                             save_strategy="no", report_to="none", bf16=True, seed=0)
    trainer = Trainer(model=model, args=args, train_dataset=data, processing_class=tok,
                      data_collator=DataCollatorForSeq2Seq(tok, model=model))
    trainer.train()
    return [round(e["loss"], 3) for e in trainer.state.log_history if "loss" in e]


def roundtrip(model, tok, outdir, forced_bos, what):
    """Save, reload, and compare decoded outputs; also that forced_bos_token_id survives in generation_config."""
    before, _ = translate(model, tok, [s for s, _ in PAIRS[:8]] + ZERO_SHOT, forced_bos)
    if forced_bos is not None:
        model.generation_config.forced_bos_token_id = forced_bos
    model.save_pretrained(outdir)
    tok.save_pretrained(outdir)
    reloaded = AutoModelForSeq2SeqLM.from_pretrained(outdir, dtype=torch.float32).to(model.device).eval()
    after, _ = translate(reloaded, tok, [s for s, _ in PAIRS[:8]] + ZERO_SHOT, forced_bos)
    report("PASS" if before == after else "FAIL", f"{what}: reloaded model gives the same {len(before)} outputs",
           sum(a != b for a, b in zip(before, after)))
    if forced_bos is not None:
        kept = reloaded.generation_config.forced_bos_token_id
        report("PASS" if kept == forced_bos else "FAIL", f"{what}: forced_bos_token_id kept in generation_config", kept)
        implicit, _ = translate(reloaded, tok, ZERO_SHOT)   # no forced_bos argument: from generation_config
        explicit, _ = translate(reloaded, tok, ZERO_SHOT, forced_bos)
        report("PASS" if implicit == explicit else "FAIL",
               f"{what}: decoding without the argument equals decoding with it")
    del reloaded
    return before


def main(name, out_root):
    checkpoint, src_lang, tgt_lang, control, fmt = CHECKPOINTS[name]
    outdir = os.path.join(out_root, name)
    os.makedirs(outdir, exist_ok=True)
    device = "cuda"
    RESULTS["checkpoint"] = checkpoint
    t0 = time.time()

    # 1. Load: files, config, tokenizer, special ids.
    from huggingface_hub import try_to_load_from_cache
    files = [f for f in ("model.safetensors", "pytorch_model.bin")
             if isinstance(try_to_load_from_cache(checkpoint, f), str)]
    tok = AutoTokenizer.from_pretrained(checkpoint)
    if src_lang:
        tok.src_lang, tok.tgt_lang = src_lang, tgt_lang
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, dtype=torch.float32).to(device).eval()
    cfg = model.config
    info = {"weight files in cache": files, "model class": type(model).__name__, "tokenizer class": type(tok).__name__,
            "model_type": cfg.model_type, "max_position_embeddings": cfg.max_position_embeddings,
            "vocab_size": cfg.vocab_size, "len(tokenizer)": len(tok), "encoder_layers": cfg.encoder_layers,
            "decoder_layers": cfg.decoder_layers, "d_model": cfg.d_model,
            "parameters": sum(p.numel() for p in model.parameters()),
            "pad/eos/decoder_start": [tok.pad_token_id, tok.eos_token_id, cfg.decoder_start_token_id],
            "generation_config forced_bos": model.generation_config.forced_bos_token_id}
    for k, v in info.items():
        report("INFO", k, v)
    RESULTS["info"] = info
    tgt_id = lang_id(tok, fmt, tgt_lang) if fmt else None

    # 2. Zero-shot, greedy and beam 5.
    for beams in (1, 5):
        texts, ids = translate(model, tok, ZERO_SHOT, tgt_id, beams)
        RESULTS[f"zero_shot_beam{beams}"] = texts
        for s, t in zip(ZERO_SHOT, texts):
            report("INFO", f"zero-shot beam {beams}: {s} -> {t}")
    if fmt:
        starts = {tuple(i[:2]) for i in ids}
        report("PASS" if starts == {(cfg.decoder_start_token_id, tgt_id)} else "FAIL",
               "generated ids start with decoder start + target code", sorted(starts))
        ctrl_id = lang_id(tok, fmt, control)
        ctrl, ctrl_ids = translate(model, tok, ZERO_SHOT, ctrl_id)
        RESULTS["control_target"] = ctrl
        for t in ctrl[:2]:
            report("INFO", f"control tgt_lang={control}: {t}")
        report("PASS" if all(i[1] == ctrl_id for i in ctrl_ids) and ctrl != RESULTS["zero_shot_beam1"] else "FAIL",
               f"tgt_lang={control} gives other outputs, each starting with its code")

    # 3. Labels: target code first (m2m100/nllb), eos last.
    enc = tok([PAIRS[0][0]], text_target=[PAIRS[0][1]])
    labels, inputs = enc["labels"][0], enc["input_ids"][0]
    RESULTS["ids"] = {"input_ids": inputs, "labels": labels}
    report("INFO", "input_ids of a made-up pair", inputs)
    report("INFO", "labels of a made-up pair", labels)
    if fmt:
        src_id = lang_id(tok, fmt, src_lang)
        ok = labels[0] == tgt_id and labels[-1] == tok.eos_token_id and inputs[0] == src_id and inputs[-1] == tok.eos_token_id
        report("PASS" if ok else "FAIL", "source = [src code] ... eos, labels = [tgt code] ... eos")
    else:
        ok = labels[-1] == tok.eos_token_id and inputs[-1] == tok.eos_token_id and labels[0] != tok.eos_token_id
        report("PASS" if ok else "FAIL", "source and labels end with eos, no language token")

    # 4. Pretrained loss vs a random model's; random init from the config.
    pre_loss = loss_on(model, tok, PAIRS[:16])
    set_seed(0)
    scratch = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(checkpoint)).to(device)
    init_loss = loss_on(scratch, tok, PAIRS[:16])
    expected = math.log(cfg.vocab_size)
    report("PASS" if abs(init_loss - expected) < 0.5 else "FAIL",
           f"random init: first loss {init_loss:.2f} vs ln(vocab {cfg.vocab_size}) = {expected:.2f}")
    report("PASS" if pre_loss < expected / 3 else "FAIL", f"pretrained loss on the same pairs: {pre_loss:.2f}")
    same_shapes = all(a.shape == b.shape for a, b in zip(scratch.parameters(), model.parameters()))
    differ = not torch.equal(next(scratch.parameters()), next(model.parameters()))
    report("PASS" if same_shapes and differ else "FAIL", "random weights: same shapes, other values")

    # 5. Training with the Trainer, then save + reload: pretrained start (all); from scratch (marian only).
    runs = [("pretrained", model, 5e-5)] + ([("scratch", scratch, 5e-4)] if name == "marian" else [])
    for what, m, lr in runs:
        m.train()
        losses = train(m, tok, os.path.join(outdir, f"trainer_{what}"), lr)
        report("PASS" if losses[-1] < losses[0] else "FAIL", f"{what}: 200 steps, logged losses", losses)
        m.eval()
        outs = roundtrip(m, tok, os.path.join(outdir, f"model_{what}"), tgt_id, what)
        RESULTS[f"after_training_{what}"] = outs
        for s, t in zip([s for s, _ in PAIRS[:2]], outs[:2]):
            report("INFO", f"{what} after training: {s} -> {t}")
    del scratch

    # 6. LoRA wraps q_proj/v_proj once per attention block: encoder self + decoder self + decoder cross.
    from peft import LoraConfig, TaskType, get_peft_model
    from peft.tuners.lora import LoraLayer
    base = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, dtype=torch.bfloat16)
    peft_model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=32, lora_dropout=0.1,
                                                 target_modules=["q_proj", "v_proj"]))
    counts = {k: sum(1 for n, mod in peft_model.named_modules() if isinstance(mod, LoraLayer) and n.endswith(k))
              for k in ("q_proj", "v_proj")}
    expect = cfg.encoder_layers + 2 * cfg.decoder_layers
    report("PASS" if counts == {"q_proj": expect, "v_proj": expect} else "FAIL",
           f"LoRA wraps {counts}, expected {expect} each ({cfg.encoder_layers} + 2 x {cfg.decoder_layers})")
    report("INFO", "LoRA trainable / total parameters", peft_model.get_nb_trainable_parameters())

    report("INFO", "seconds", round(time.time() - t0))
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
