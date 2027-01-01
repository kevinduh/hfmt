"""What is specific to an encoder-decoder model family (feature 20_seq2seq).

The family of a checkpoint is its ``model_type`` (``config.json``), looked up in ``FAMILIES``; there is no config key
for it. Each family holds its rules (``check``, run at launch by ``grid.py`` on the checkpoint's ``config.json``).
Tokenizer and architecture are always the checkpoint's own.

Families:
- ``marian``: OpusMT's models. No source language; ``tgt_lang`` only for multilingual checkpoints, which take a
  ``>>tgt<<`` tag before the source.
- ``m2m_100``: M2M100 and NLLB (NLLB checkpoints are M2M100 models with an ``NllbTokenizer``). Both languages, in the
  tokenizer's format: ``de``/``en`` (M2M100), ``deu_Latn``/``eng_Latn`` (NLLB).

Imports nothing heavy at the top, so ``grid.py`` can use the rules on a login node.
"""


class Marian:
    """OpusMT's Marian models."""

    @staticmethod
    def check(seq2seq):
        """Problems with the ``seq2seq`` block for this family, as a list of messages."""
        if seq2seq.src_lang is not None:
            return [f"seq2seq.src_lang={seq2seq.src_lang}: Marian checkpoints take no source language; remove it"]
        return []


class M2M100:
    """M2M100 and NLLB."""

    @staticmethod
    def check(seq2seq):
        missing = [k for k in ("src_lang", "tgt_lang") if getattr(seq2seq, k) is None]
        if missing:
            return [f"seq2seq.{k} is unset: M2M100/NLLB checkpoints need both languages "
                    "(e.g. de/en for M2M100, deu_Latn/eng_Latn for NLLB)" for k in missing]
        return []


FAMILIES = {"marian": Marian, "m2m_100": M2M100}


def family(model_type):
    """The family class for a checkpoint's ``model_type``; ``ValueError`` for one we don't know."""
    if model_type not in FAMILIES:
        raise ValueError(f"model_type={model_type!r} is not a seq2seq family we know: {' | '.join(FAMILIES)}")
    return FAMILIES[model_type]


def check(seq2seq, model_config):
    """All problems of a ``seq2seq`` block against the checkpoint's ``config.json`` (a dict): an unknown family, the
    family's own rules, and ``max_length`` beyond the model's positions. Returns a list of messages."""
    try:
        fam = family(model_config.get("model_type"))
    except ValueError as e:
        return [str(e)]
    problems = fam.check(seq2seq)
    positions = model_config.get("max_position_embeddings")
    if positions is not None and seq2seq.max_length > positions:
        problems.append(f"seq2seq.max_length={seq2seq.max_length}: the checkpoint has {positions} positions")
    return problems


# ---------------------------------------------------------------------------------------------------------------
# Loading, encoding and decoding (torch and transformers imported inside the functions).

def source_prefix(cfg, model_type):
    """Text put before every source: Marian's ``>>tgt<< `` tag when ``tgt_lang`` is set, else nothing."""
    if model_type == "marian" and cfg.seq2seq.tgt_lang is not None:
        return f">>{cfg.seq2seq.tgt_lang}<< "
    return ""


def language_id(tokenizer, lang):
    """The token id of language code ``lang`` (M2M100: ``__en__`` via ``get_lang_id``; NLLB: ``eng_Latn``).
    ``ValueError`` for a code the tokenizer doesn't know, which would otherwise become the unknown token."""
    lang_id = tokenizer.get_lang_id(lang) if hasattr(tokenizer, "get_lang_id") else tokenizer.convert_tokens_to_ids(lang)
    if lang_id is None or lang_id == tokenizer.unk_token_id:
        raise ValueError(f"language code {lang!r} is not a token of {type(tokenizer).__name__}")
    return lang_id


def prepare_tokenizer(tokenizer, cfg):
    """Set the source and target languages on an M2M100/NLLB tokenizer, so sources start with the source code and
    labels with the target code (group A of features/20_seq2seq/todo.md)."""
    if cfg.seq2seq.src_lang is not None and hasattr(tokenizer, "src_lang"):
        language_id(tokenizer, cfg.seq2seq.src_lang)
        tokenizer.src_lang = cfg.seq2seq.src_lang
    if cfg.seq2seq.tgt_lang is not None and hasattr(tokenizer, "tgt_lang"):
        language_id(tokenizer, cfg.seq2seq.tgt_lang)
        tokenizer.tgt_lang = cfg.seq2seq.tgt_lang
    return tokenizer


def prepare_model(model, cfg):
    """M2M100/NLLB: the target code as the first generated token (``generation_config.forced_bos_token_id``; unset
    in the downloaded checkpoints), so generation needs no extra argument and ``save_pretrained`` keeps it."""
    if family(model.config.model_type) is M2M100:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint)
        model.generation_config.forced_bos_token_id = language_id(tokenizer, cfg.seq2seq.tgt_lang)
    return model


def load_model(cfg, device, dtype, load_kwargs):
    """``cfg.checkpoint`` as an encoder-decoder model: its weights (``init: pretrained``; ``load_kwargs`` carries the
    4-bit settings for qlora, see ``mt_model.load_base_model``) or random weights from its config (``init: scratch``,
    seeded with ``train.seed``)."""
    import logging
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, set_seed

    if cfg.seq2seq.init == "scratch":
        set_seed(cfg.train.seed)
        model = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(cfg.checkpoint), dtype=dtype).to(device)
        logging.info(f"seq2seq: random weights from the config of {cfg.checkpoint} (seed {cfg.train.seed})")
        if load_kwargs:
            logging.warning("seq2seq: a model built from its config isn't quantized: 4-bit settings not applied")
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg.checkpoint, dtype=dtype, **load_kwargs)
        if not load_kwargs:
            model = model.to(device)
    return prepare_model(model, cfg)


def encode(batch, tokenizer, cfg, model_type):
    """Batched map for training: ``src``/``trg`` text -> ``input_ids``, ``attention_mask``, ``labels``, each side cut
    at ``seq2seq.max_length`` tokens. Also returns ``cut`` (1 where either side was cut), for the log."""
    prefix = source_prefix(cfg, model_type)
    limit = cfg.seq2seq.max_length
    enc = tokenizer([prefix + s for s in batch["src"]], text_target=batch["trg"], truncation=True, max_length=limit)
    full = tokenizer([prefix + s for s in batch["src"]], text_target=batch["trg"])
    enc["cut"] = [int(len(a) > limit or len(b) > limit) for a, b in zip(full["input_ids"], full["labels"])]
    return enc


def shift_right(labels, pad_token_id, decoder_start_token_id):
    """Decoder inputs from labels, as the models' own ``shift_tokens_right`` does: the start token first, the labels
    moved one place right, the loss mask (-100) replaced by pad."""
    shifted = labels.new_full(labels.shape, pad_token_id)
    shifted[:, 1:] = labels[:, :-1]
    shifted[:, 0] = decoder_start_token_id
    return shifted.masked_fill(shifted == -100, pad_token_id)


def collator(tokenizer, model):
    """``DataCollatorForSeq2Seq``, plus ``decoder_input_ids`` for models that can't make them from the labels
    themselves (M2M100/NLLB have no ``prepare_decoder_input_ids_from_labels``; Marian has). Needed with label
    smoothing: the Trainer then takes ``labels`` out of the batch before the forward pass, and without labels an
    M2M100 model gets no decoder input at all."""
    from transformers import DataCollatorForSeq2Seq

    base = DataCollatorForSeq2Seq(tokenizer, model=model)
    if hasattr(model, "prepare_decoder_input_ids_from_labels"):
        return base
    pad, start = model.config.pad_token_id, model.config.decoder_start_token_id

    def collate(features):
        batch = base(features)
        batch["decoder_input_ids"] = shift_right(batch["labels"], pad, start)
        return batch

    return collate


def inference_on_eval_data(tokenizer, model, eval_data, predictions_file, device, prefix, decode, text_field="text"):
    """The encoder-decoder counterpart of ``mt_model.inference_on_eval_data`` (same arguments; ``prefix`` is
    ``source_prefix``): right padding, sources cut at ``decode.max_length`` (and at the model's positions), the whole
    output decoded. Writes one hypothesis per line and returns them."""
    import logging
    import time
    import torch
    from torch.utils.data import DataLoader

    limit = decode.max_length
    positions = getattr(model.config, "max_position_embeddings", None)
    if positions is not None:
        limit = min(limit, positions)
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    hyps, n_cut, longest = [], 0, 0
    start = time.time()
    with open(predictions_file, "w") as out, torch.no_grad():
        for batch in DataLoader(eval_data, batch_size=decode.batch_size, shuffle=False):
            sources = [prefix + s for s in batch[text_field]]
            inputs = tokenizer(sources, return_tensors="pt", padding=True, truncation=True, max_length=limit).to(device)
            outputs = model.generate(**inputs, max_new_tokens=decode.max_new_tokens, num_beams=decode.num_beams,
                                     do_sample=decode.do_sample)
            for text in tokenizer.batch_decode(outputs, skip_special_tokens=True):
                text = text.strip().replace("\n", " ")
                out.write(text + "\n")
                hyps.append(text)
            lengths = [len(ids) for ids in tokenizer(sources)["input_ids"]]
            n_cut += sum(n > limit for n in lengths)
            longest = max(longest, *lengths)
    tokenizer.padding_side = original_padding_side
    logging.info(f"Testing - Elapsed time for {len(eval_data)} sentences: {time.time() - start:.1f}s")
    logging.info(f"Testing - {n_cut} sources were cut off at {limit} tokens, longest source length={longest}")
    return hyps
