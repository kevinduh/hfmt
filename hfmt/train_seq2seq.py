"""Training of an encoder-decoder MT model: Marian (OpusMT), M2M100 or NLLB (Hydra-driven, feature 20_seq2seq).

From the checkpoint's weights (``seq2seq.init: pretrained``) or from random weights built from its config
(``seq2seq.init: scratch``); tokenizer and architecture are always the checkpoint's. The family's own parts (languages,
Marian's ``>>tgt<<`` tag, loading) are in ``seq2seq_model.py``; the rest is SFT's: the MT callback (dev BLEU, early
stopping), resume, ``model/`` with ``training_info.yaml`` and its dev check, and test decoding into ``test<i>.pred.trg``
and ``scores.json`` with ``mt_model.decode_test_sets``. W&B gets the config and numbers only (CLAUDE.md).

Normally launched by `egs/launch.sh train_seq2seq`. Direct single run (debugging; output goes to Hydra's default folder
unless hydra.run.dir=... is given; local_setting.sh provides the data location):
    source egs/tedtalks/de-en/local_setting.sh
    python -m hfmt.train_seq2seq --config-dir egs/tedtalks/de-en --config-name seq2seq_nllb_finetune [overrides]

Heavy imports (torch, transformers, ...) live inside functions so config-only use stays fast.
"""

import logging
import os
import time

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from hfmt.hydra_config import Config, apply_forced_train, check_config, register_configs
from hfmt.mt_model import decode_test_sets, inference_on_eval_data, load_tokenizer, score
from hfmt.seq2seq_model import collator, encode, source_prefix
from hfmt.sft_translation import DECODE_METRICS, check_model_dev_scores, make_mt_callback
from hfmt.train_common import build_model, init_wandb, inspect_first_batch, save_model, train, trainer_args


def load_pairs(cfg):
    """``train`` and ``dev`` as ``src``/``trg`` columns: each side's files read in list order, joined line by line,
    as in ``sft_translation.py``."""
    from datasets import DatasetDict, concatenate_datasets, load_dataset

    train, dev = cfg.data.train, cfg.data.dev
    logging.info(f"Loading data... train={OmegaConf.to_container(train)} dev={OmegaConf.to_container(dev)}")
    src = load_dataset("text", data_files={"train": list(train.src), "dev": list(dev.src)}).rename_column("text", "src")
    trg = load_dataset("text", data_files={"train": list(train.trg), "dev": list(dev.trg)}).rename_column("text", "trg")
    return DatasetDict({split: concatenate_datasets([src[split], trg[split]], axis=1) for split in ("train", "dev")})


@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    import datasets
    import torch
    from transformers import Trainer, TrainingArguments

    check_config(cfg)
    if cfg.seq2seq is None:
        raise SystemExit("train_seq2seq: no seq2seq block in the config; an SFT config runs with sft_translation.py")
    for key, old, new, reason in apply_forced_train(cfg):   # set already in a run_config.yaml saved by launch.sh
        logging.info(f"seq2seq: train.{key} {old} -> {new} ({reason})")
    outdir = HydraConfig.get().runtime.output_dir
    logging.info(f"Run folder: {outdir}")
    logging.info(f"Config:\n{OmegaConf.to_yaml(cfg, resolve=True)}")
    os.environ["WANDB_LOG_MODEL"] = "false"          # never upload models to W&B
    os.environ["WANDB_CONSOLE"] = "off"              # never upload console output (it has example text)
    os.environ["WANDB_ERROR_REPORTING"] = "false"    # no error reports (exception text) from the wandb package itself
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Resume: egs/job.sh train_seq2seq_resume sets HFMT_SFT_RESUME=1, as for SFT (feature 12).
    resume = os.environ.get("HFMT_SFT_RESUME") == "1"
    logging.info(f"Resume from the last checkpoint: {resume}")
    init_wandb(cfg, outdir, resume)                  # config + aggregate metrics only (CLAUDE.md)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets.config.HF_DATASETS_OFFLINE = True
    tokenizer = load_tokenizer(cfg.checkpoint, cfg)  # with the run's languages (M2M100/NLLB)

    ## Model (pretrained or random weights; LoRA if peft says so), then the data encoded for it
    logging.info("======== Model ========")
    model, use_bf16 = build_model(cfg, device, tokenizer)
    model_type = model.config.model_type
    prefix = source_prefix(cfg, model_type)
    logging.info(f"seq2seq: family {model_type}, init {cfg.seq2seq.init}, src_lang {cfg.seq2seq.src_lang}, "
                 f"tgt_lang {cfg.seq2seq.tgt_lang}, source prefix {prefix!r}, "
                 f"forced_bos_token_id {model.generation_config.forced_bos_token_id}")

    logging.info("======== Loading data ========")
    start = time.time()
    pairs = load_pairs(cfg)
    encoded = pairs.map(encode, batched=True, remove_columns=["src", "trg"],
                        fn_kwargs={"tokenizer": tokenizer, "cfg": cfg, "model_type": model_type})
    for split in ("train", "dev"):
        logging.info(f"{split}: {len(encoded[split]):,} pairs, {sum(encoded[split]['cut']):,} cut at "
                     f"seq2seq.max_length={cfg.seq2seq.max_length} tokens")
    encoded = encoded.remove_columns("cut")
    logging.info(f"Loading data - Elapsed time: {time.time() - start:.1f}s")

    ## Trainer: transformers' own (TRL's SFTConfig keys don't apply, hydra_config.SEQ2SEQ_FORCED_TRAIN)
    training_args = trainer_args(cfg, outdir, use_bf16, args_class=TrainingArguments)
    trainer = Trainer(model=model, args=training_args, train_dataset=encoded["train"], eval_dataset=encoded["dev"],
                      data_collator=collator(tokenizer, model), processing_class=tokenizer)
    inspect_first_batch(trainer, tokenizer, model)
    trainer.add_callback(make_mt_callback(early_stopping_patience=cfg.train.early_stopping_patience,
                                          early_stopping_threshold=cfg.train.early_stopping_threshold,
                                          data=pairs["dev"], model=model, tokenizer=tokenizer, outdir=outdir,
                                          device=device, instruction_prefix=prefix, decode=cfg.decode,
                                          interval=cfg.train.inference_callback_interval))

    ## Training, model/, and a dev decode of model/ against the callback's BLEU at its step (as in SFT)
    train(trainer, model, cfg, outdir, resume)
    model, info = save_model(trainer, model, tokenizer, outdir)
    logging.info("======== Dev decoding of model/ ========")
    dev_preds = inference_on_eval_data(tokenizer, model, pairs["dev"], os.path.join(outdir, "dev.model.pred"), device,
                                       prefix, cfg.decode, "src")
    info.update(check_model_dev_scores(trainer.state.log_history, info["model_global_step"],
                                       score(dev_preds, pairs["dev"]["trg"])))
    log = logging.error if info["model_dev_check"].startswith("MISMATCH") else logging.info
    log(f"model/ dev check: {info['model_dev_check']} (dev scores {info['model_dev_scores']})")
    OmegaConf.save(OmegaConf.create(info), os.path.join(outdir, "model", "training_info.yaml"))
    logging.info(f"model/ holds step {info['model_global_step']} "
                 f"({info['metric_for_best_model']} best {info['best_metric']} at step {info['best_global_step']})")
    import wandb
    if wandb.run is not None:                          # numbers only (CLAUDE.md)
        wandb.run.summary.update({f"dev/model/{k}": v for k, v in info["model_dev_scores"].items()})

    ## Test sets (skipped when the dataset has none)
    logging.info("======== Testing ========")
    if cfg.data.test is not None and cfg.data.test.src:
        results = decode_test_sets(cfg, tokenizer, model, outdir, device)   # test<i>.pred.trg + scores.json
        if wandb.run is not None:                                          # numbers only, no paths (CLAUDE.md)
            for name, r in results.items():
                for k in (m.removeprefix("eval_") for m in DECODE_METRICS):
                    if k in r:
                        wandb.run.summary[f"test/{name}/{k}"] = r[k]
    else:
        logging.info("No test files (data.test.src) -- skipping test decoding.")


register_configs()

if __name__ == "__main__":
    main()
