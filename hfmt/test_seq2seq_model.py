"""Tests for hfmt/seq2seq_model.py and the seq2seq branches of hfmt/mt_model.py (feature 20_seq2seq). Needs a GPU and
the three checkpoints (Helsinki-NLP/opus-mt-de-en, facebook/m2m100_418M, facebook/nllb-200-distilled-600M).

Made-up sentences only. The expected ids and outputs were measured in group A of features/20_seq2seq/todo.md
(check_checkpoints.py), by other code: the Transformers calls directly, not ours.

Run standalone on a GPU node (pytest isn't installed in our environments):
    python hfmt/test_seq2seq_model.py
"""

import os
import sys
import tempfile

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hfmt import seq2seq_model  # noqa: E402
from hfmt.mt_model import decode_test_sets, inference_on_eval_data, load_base_model, load_tokenizer  # noqa: E402

MARIAN, M2M, NLLB = "Helsinki-NLP/opus-mt-de-en", "facebook/m2m100_418M", "facebook/nllb-200-distilled-600M"
LANGS = {MARIAN: (None, None), M2M: ("de", "en"), NLLB: ("deu_Latn", "eng_Latn")}
PAIR = ("Der Hund schläft im Garten.", "The dog sleeps in the garden.")
# Group A's measurements (results.json): the ids of PAIR, and greedy zero-shot outputs.
IDS = {MARIAN: ([119, 9162, 36367, 49, 2728, 3, 0], [36, 7296, 5629, 6, 5, 4, 3124, 3, 0]),
       M2M: ([128020, 2301, 62190, 1813, 10778, 1424, 569, 94299, 5, 2],
             [128022, 1658, 9232, 120465, 55, 28, 1197, 121529, 5, 2]),
       NLLB: ([256042, 6856, 108922, 4055, 8137, 1210, 456, 17309, 698, 248075, 2],
              [256047, 1617, 6658, 10, 5978, 3222, 108, 349, 165848, 248075, 2])}
TARGET_ID = {M2M: 128022, NLLB: 256047}
SOURCES = ["Das Haus ist sehr alt.", "Meine Schwester trinkt jeden Morgen Kaffee."]
ZERO_SHOT = {MARIAN: ["The house is very old.", "My sister drinks coffee every morning."],
             M2M: ["The house is very old.", "My sister drinks coffee every morning."],
             NLLB: ["The house is very old.", "My sister drinks coffee every morning."]}
DECODE = {"max_length": 1024, "max_new_tokens": 64, "num_beams": 1, "do_sample": False, "batch_size": 16}


def config(checkpoint, init="pretrained", mode="full", tgt_lang=None, test=None):
    src, tgt = LANGS[checkpoint]
    return OmegaConf.create({
        "checkpoint": checkpoint, "instruction": None, "peft": {"mode": mode}, "train": {"seed": 42},
        "decode": DECODE, "data": {"test": test},
        "seq2seq": {"init": init, "max_length": 256, "src_lang": src, "tgt_lang": tgt_lang or tgt}})


def test_encode_gives_group_a_ids():
    for checkpoint in (MARIAN, M2M, NLLB):
        cfg = config(checkpoint)
        tok = load_tokenizer(checkpoint, cfg)
        model_type = "marian" if checkpoint == MARIAN else "m2m_100"
        enc = seq2seq_model.encode({"src": [PAIR[0]], "trg": [PAIR[1]]}, tok, cfg, model_type)
        assert (enc["input_ids"][0], enc["labels"][0]) == IDS[checkpoint], checkpoint
        assert enc["cut"] == [0]
        short = OmegaConf.merge(cfg, {"seq2seq": {"max_length": 4}})
        enc = seq2seq_model.encode({"src": [PAIR[0]], "trg": [PAIR[1]]}, tok, short, model_type)
        assert len(enc["input_ids"][0]) == 4 and len(enc["labels"][0]) == 4 and enc["cut"] == [1]


def test_unknown_language_code_is_an_error():
    try:
        load_tokenizer(NLLB, config(NLLB, tgt_lang="english"))
        assert False
    except ValueError:
        pass


def test_source_prefix():
    assert seq2seq_model.source_prefix(config(MARIAN, tgt_lang="eng"), "marian") == ">>eng<< "
    assert seq2seq_model.source_prefix(config(MARIAN), "marian") == ""
    assert seq2seq_model.source_prefix(config(NLLB), "m2m_100") == ""


def test_load_prepare_and_decode_through_mt_model():
    for checkpoint in (MARIAN, M2M, NLLB):
        cfg = config(checkpoint)
        model, _ = load_base_model(cfg, "cuda")
        assert next(model.parameters()).dtype == torch.float32                    # peft.mode full: fp32
        assert model.generation_config.forced_bos_token_id == TARGET_ID.get(checkpoint), checkpoint
        tok = load_tokenizer(checkpoint, cfg)
        out = os.path.join(tempfile.mkdtemp(), "pred")
        model.eval()
        hyps = inference_on_eval_data(tok, model, [{"text": s} for s in SOURCES], out, "cuda", "", cfg.decode)
        assert hyps == ZERO_SHOT[checkpoint], (checkpoint, hyps)
        assert open(out).read().splitlines() == hyps
        del model


def test_decode_test_sets_scores_a_file():
    tmp = tempfile.mkdtemp()
    src, ref = os.path.join(tmp, "t.de"), os.path.join(tmp, "t.en")
    open(src, "w").write("\n".join(SOURCES) + "\n")
    open(ref, "w").write("\n".join(ZERO_SHOT[NLLB]) + "\n")
    cfg = config(NLLB, test={"src": [src], "trg": [ref]})
    model, _ = load_base_model(cfg, "cuda")
    model.eval()
    results = decode_test_sets(cfg, load_tokenizer(NLLB, cfg), model, tmp, "cuda")
    assert results["test1"]["sp_bleu"] == 100.0 and results["test1"]["ter"] == 0.0
    assert open(os.path.join(tmp, "test1.pred.trg")).read().splitlines() == ZERO_SHOT[NLLB]


def test_collator_gives_the_models_own_decoder_inputs():
    """M2M100 (no prepare_decoder_input_ids_from_labels): our decoder_input_ids equal the model's own shift; Marian
    keeps DataCollatorForSeq2Seq's. The loss with them equals the model's loss from labels alone."""
    from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right
    pairs = [PAIR, ("Das Kind lacht.", "The child laughs.")]
    for checkpoint in (M2M, MARIAN):
        cfg = config(checkpoint)
        tok = load_tokenizer(checkpoint, cfg)
        model, _ = load_base_model(cfg, "cuda")
        model.eval()
        model_type = model.config.model_type
        features = [{k: v[0] for k, v in seq2seq_model.encode({"src": [s], "trg": [t]}, tok, cfg, model_type).items()
                     if k != "cut"} for s, t in pairs]
        batch = seq2seq_model.collator(tok, model)(features)
        expected = shift_tokens_right(batch["labels"], model.config.pad_token_id, model.config.decoder_start_token_id)
        assert torch.equal(batch["decoder_input_ids"], expected), checkpoint
        batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.no_grad():
            with_inputs = model(**batch).loss
            from_labels = model(**{k: v for k, v in batch.items() if k != "decoder_input_ids"}).loss
        assert torch.allclose(with_inputs, from_labels), (checkpoint, with_inputs, from_labels)
        del model


def test_scratch_weights_and_lora_precision():
    pretrained, _ = load_base_model(config(MARIAN), "cuda")
    scratch, _ = load_base_model(config(MARIAN, init="scratch"), "cuda")
    again, _ = load_base_model(config(MARIAN, init="scratch"), "cuda")
    pairs = list(zip(scratch.parameters(), pretrained.parameters()))
    assert all(a.shape == b.shape for a, b in pairs) and not torch.equal(pairs[0][0], pairs[0][1])
    assert all(torch.equal(a, b) for a, b in zip(scratch.parameters(), again.parameters()))   # same seed, same weights
    lora, _ = load_base_model(config(MARIAN, mode="lora"), "cuda")
    assert next(lora.parameters()).dtype in (torch.bfloat16, torch.float16)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}", flush=True)
    print(f"\n{len(fns)} passed")
