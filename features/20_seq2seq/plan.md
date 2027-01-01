# 20_seq2seq: plan (v3, final)

Status: **final** (2026-12-31); progress in `todo.md`. v1 (a separate `s2s_egs/` tree with its own tokenizer
step and model sizes) was dropped when the request was narrowed to checkpoints as they are published. v3 adds NLLB and
M2M100 and replaces the per-family config idea of v2 with one `seq2seq` block.

Labels: "read" = found by reading code or the installed packages (`env/hfmt-core-tfmr-5.18/`); "tested" = a run showed it;
"suspected" = a run still has to show it. Heavy checks run on a GPU node, never on the login node: the developer's two parked H200 jobs
(1507796, 1507794, rack3n05) with `srun --jobid=<id> --overlap -c 8`, outputs on `/expscratch` (the node doesn't see `/tmp`).

## Decisions so far (developer, 2026-12-31)

- Models: Marian (as OpusMT publishes it), M2M100 and NLLB, each with its checkpoint's own tokenizer and architecture, trained
  from scratch (random weights) or from the pretrained weights. No tokenizer training, no architecture options.
- Stays in `egs/` and `conf/`, the SFT branch, with a new script beside `sft_translation.py`.
- The script is `hfmt/train_seq2seq.py` (it replaces the old one of that name); the launch kind is `train_seq2seq`.
- Room for Whisper and SeamlessM4T later; no audio code now.
- `instruction` becomes `Optional[str] = None` in the schema; `check_config` refuses SFT and CPT configs without it and
  seq2seq configs with it (H4).
- The optional `seq2seq` block marks a seq2seq run (H1); the family comes from the checkpoint's `model_type`, no key (H2).
- Family rules are checked at launch: the login node reaches the Hugging Face Hub, so `grid.py` reads the checkpoint's
  `config.json` (H3).
- No new `train` keys (H6).
- No checks on `peft` for seq2seq: the user's responsibility. SFT-only train keys are forced off (H5).
- Design choices are not made from the example dataset (TED): model, from-scratch vs pretrained and hyperparameters are the
  user's per experiment. The code refuses only what can't work.

## Open questions

The config questions (H1 to H6) are in §3, with a proposal for each. Other ones:

| # | Question | Proposal |
|---|---|---|
| Q1 | TED direction | **Decided: de -> en**: `ted_*_en-de.de.sent` source, `.en.sent` target |
| Q2 | TED splits | **Decided: `ted_dev` as dev, `ted_test1` as the test set** (`test2` not used) |
| Q3 | Decoding | **Decided: `conf/decode/default.yaml` as it is**, no new decode option (beam size by override, e.g. `decode.num_beams=5`) |
| Q4 | Best checkpoint in the seq2seq schedules | **Decided.** Dev `sp_bleu` (`metric_for_best_model: eval_sp_bleu`): with label smoothing, loss and BLEU can disagree. A default, overridable |
| Q5 | `merge` of a seq2seq LoRA run | Allowed, at almost no cost: `merge_trained_model` gets its base from `load_base_model`, which hands seq2seq configs to `seq2seq_model` (§4), so `merge_model.py` and `merge_trained_model` need no change, and `grid.py` simply doesn't refuse it |

## What we know already

**Example data** (counted, no content read): `/exp/kduh/data/mt/tedtalks/multitarget/RAWTXT/`, 20 languages paired with English.

| Split | Files | Lines |
|---|---|---|
| train | `ted_train_en-de.{de,en}.sent` | 152,606, no empty lines; about 17 words a line, longest 115 |
| dev | `ted_dev_en-de.{de,en}.sent` | 1,958 |
| test1 | `ted_test1_en-de.{de,en}.sent` | 1,982 |
| test2 | `ted_test2_en-de.{de,en}.sent` | 2,209 (not used, Q2) |

The `.sent` files look untokenized, so sacreBLEU's own tokenization applies, as in SFT.

**Code and packages:**

| # | Finding | Label | Consequence |
|---|---|---|---|
| F1 | `hfmt-core-tfmr-5.18` has transformers 5.18.0, sentencepiece 0.2.3 (the Marian, M2M100 and NLLB tokenizers need it), peft 0.22.0 | read | No new environment |
| F2 | The old `train_seq2seq.py` passes `overwrite_output_dir` and `tokenizer=`; neither exists in 5.18 or 5.8 (`processing_class` now) | read | It should fail in both (suspected, not run). Replaced |
| F3 | `mt_model.load_base_model`, `load_trained_model`, `merge_trained_model` use `AutoModelForCausalLM`; `inference_on_eval_data` renders chat prompts and cuts the prompt off the output | read | The one place that must learn about encoder-decoder models (§4) |
| F4 | `train_common.build_model` uses `TaskType.CAUSAL_LM`; `trainer_args` builds TRL's `SFTConfig` | read | Small parameters (§4) |
| F5 | `init_wandb`, `train` (resume, full-weight reload), `save_model`, `training_info`, `inspect_first_batch`, `score`, `decode_test_sets`, and `sft_translation`'s `make_mt_callback`, `check_model_dev_scores` don't depend on the model type, except through F3 | read | Reused as they are |
| F6 | `grid.py` tells SFT from CPT by the `cpt` block (`_check_kind`), forces CPT's train keys (`apply_cpt_overrides`); `main()` maps `--cpt` to `main_sft(kind="cpt")`; `egs/launch.sh` passes `--<kind>` for every kind but sft | read | A third kind follows the same pattern, about 20 lines |
| F7 | `tools/run_status.py` tells the kind from the `cpt` block and writes `launch.sh <kind>` into its fix commands | read | Needs the third kind too |
| F8 | transformers has no NLLB model code, only `NllbTokenizer`: NLLB checkpoints are `M2M100ForConditionalGeneration` (`model_type: m2m_100`) | read | M2M100 and NLLB are one family |
| F9 | `NllbTokenizer` and `M2M100Tokenizer` take `src_lang`/`tgt_lang`: the source becomes `[src code] text </s>`, the labels `[tgt code] text </s>` (NLLB: with the default `legacy_behaviour=False`; `True` puts the code at the end). Codes: `deu_Latn` (NLLB), `de` (M2M100, token `__de__`) | read | The family sets both on the tokenizer; generation forces the target code as first token (`forced_bos_token_id`) |
| F10 | `M2M100Config` defaults to `max_position_embeddings: 1024`; Marian checkpoints use 512 | read (defaults; each checkpoint's own value to check) | The length check reads it from the checkpoint |
| F11 | A SentencePiece model saved as a `MarianTokenizer` reloads with `AutoTokenizer` and gives back the original text | tested (made-up text; on the login node by mistake) | Only a small sign. Loading the real checkpoints is untested |

Licenses (from memory, to check on each model card): M2M100 MIT, NLLB CC-BY-NC 4.0 (non-commercial), OpusMT varies by
model; noted in the README.

Not known yet (group A): whether `Helsinki-NLP/opus-mt-de-en`, `facebook/m2m100_418M` and `facebook/nllb-200-distilled-600M`
load and decode correctly in 5.18; random init from their configs; training, save and reload; LoRA on them.

## Design

### 1. Usage

```bash
bash egs/launch.sh train_seq2seq egs/tedtalks/de-en/seq2seq_opus_mt_scratch.yaml    # 1 run, or a grid, as sft
bash egs/launch.sh train_seq2seq egs/tedtalks/de-en/seq2seq_nllb_finetune.yaml
bash egs/launch.sh train_seq2seq <run folder>/run_config.yaml [slurm.*]             # resume
bash egs/launch.sh inf <run folder>/run_config.yaml [overrides]                     # -> <run folder>/inf/<inf_name>/
bash egs/launch.sh inf egs/tedtalks/de-en/seq2seq_nllb_finetune.yaml                # the checkpoint as downloaded (zero-shot)
```

`sft`, `cpt` and `train_seq2seq` refuse each other's configs. `inf` needs nothing new on the command line: the saved config
says it is a seq2seq run. `inf` of a from-scratch experiment yaml is refused: there are no trained weights to decode.

### 2. Files

| File | Change |
|---|---|
| `hfmt/train_seq2seq.py` | Rewritten: the Hydra script beside `sft_translation.py`. Data as pairs, the family's batching, `Trainer`, the MT callback, `model/`, resume, test decoding |
| `hfmt/seq2seq_model.py` (new) | What is specific to a model family (§4): `marian` and `m2m100` |
| `hfmt/mt_model.py` | Loading and `inference_on_eval_data` hand seq2seq configs/models to `seq2seq_model` (§4). The causal-LM code stays as it is |
| `hfmt/train_common.py` | `build_model`: the PEFT task type from the config. `trainer_args`: the arguments class as a parameter (`TrainingArguments` for seq2seq, `SFTConfig` as now) |
| `hfmt/hydra_config.py` | The `seq2seq` block, `instruction` optional, checks, forced train keys (§3) |
| `hfmt/grid.py` | The third kind (F6) |
| `egs/launch.sh`, `egs/job.sh` | Kinds `train_seq2seq`, `train_seq2seq_resume` (requeue as for sft and cpt) |
| `tools/run_status.py` | The third kind (F7) |
| `conf/` | `seq2seq/default.yaml`; `train/seq2seq_scratch.yaml`, `train/seq2seq_finetune.yaml`; no new decode option (Q3) |
| `egs/tedtalks/de-en/` | `dataset.yaml`, `local_setting.sh.example`, experiments. `.gitignore`: `egs/**/seq2seq_*.yaml`, as for `sft_*` |
| Removed | `egs/translation/train_seq2seq_{marian,t5}.sh` and their mentions in CLAUDE.md and README |

### 3. Hydra config

**One `seq2seq` block for every family, not one per family.** Its keys are the settings a seq2seq run has and an SFT run
doesn't; which family a run uses comes from the checkpoint (H2):

| Key | Type | Meaning |
|---|---|---|
| `init` | `scratch` \| `pretrained` | random weights from the checkpoint's config, or its weights |
| `max_length` | int | training truncation of source and target, in tokens; at most the checkpoint's positions (F10) |
| `src_lang` | optional str | source language code in the family's format: `deu_Latn` (NLLB), `de` (M2M100); unset for Marian |
| `tgt_lang` | optional str | target language code: `eng_Latn`, `en`; for Marian only with multilingual OpusMT models, which take a `>>eng<<` tag before the source |

`conf/seq2seq/` has one option, `default.yaml` (`init: pretrained`, `max_length: 256`, no languages), as `conf/cpt/` has
`default.yaml`. Experiments pull it in with `- seq2seq: default` and set what differs:

```yaml
# seq2seq_nllb_finetune.yaml: this experiment is for fine-tuning NLLB-200 600M on TED de-en.
defaults:
  - config
  - dataset
  - seq2seq: default                 # before the override lines (Hydra's rule)
  - override peft: full_finetune
  - override train: seq2seq_finetune
  - _self_
run_name: seq2seq_nllb_finetune
checkpoint: facebook/nllb-200-distilled-600M
seq2seq:
  src_lang: deu_Latn
  tgt_lang: eng_Latn
```

A from-scratch OpusMT experiment differs in `checkpoint: Helsinki-NLP/opus-mt-de-en`, `override train: seq2seq_scratch`,
`seq2seq.init: scratch` and no languages.

| # | Question | Options | Proposal |
|---|---|---|---|
| H1 | What marks a seq2seq run? | (a) the optional `seq2seq` block, as `cpt` marks CPT; (b) a top-level key such as `model_type` | **Decided: (a).** Same rule as CPT in `grid.py`, `run_status.py` and saved configs |
| H2 | Where does the family come from? | (a) the checkpoint's `model_type` (`marian`, `m2m_100`), looked up in `seq2seq_model.FAMILIES`; (b) a `seq2seq.family` key | **Decided: (a).** A key would only repeat what the checkpoint says, and could disagree with it. An unknown `model_type` is an error that lists the known ones |
| H3 | When are the family's rules checked (languages needed, `max_length` within positions)? | (a) at launch: `grid.py` reads the checkpoint's `config.json` (a local folder, or one small file from the Hub with `huggingface_hub`; no torch, no transformers); (b) at job start only | **Decided: (a)** (the login node reaches the Hub), so a mistake fails before submitting. The job checks again when it loads the tokenizer, which also checks that the language codes are tokens it knows. |
| H4 | `instruction`: required today, and seq2seq has no prompt | (a) make it optional in the schema; SFT requires it (as now, by `check_config`), seq2seq refuses it; (b) reuse it as text before the source | **Decided (developer, 2026-12-31): (a), `Optional[str] = None` + `check_config`.** The languages go through `src_lang`/`tgt_lang`, so nothing is left for it to do. No default: the schema has `Optional[str] = None`, and `check_config` (at launch in `grid.py`, again at job start) refuses an SFT or CPT config without it, as the missing-values check does today, and a seq2seq config with it. So a forgotten instruction still fails before anything is submitted. `""` stays allowed for SFT, as today. Saved configs all have it, so they load unchanged. CPT keeps requiring it, as today |
| H5 | `peft` and `train` keys that don't apply | `peft`: no checks; `completion_only_loss` and `packing` forced off, as `CPT_FORCED_TRAIN` does for CPT (one dict `SEQ2SEQ_FORCED_TRAIN` next to it, one function for both; a command-line override of them is refused, as for CPT) | **Decided (developer, 2026-12-31).** peft is the user's responsibility: full, lora and qlora go through as for SFT, also with `init: scratch`. Seq2seq loading follows `peft.mode` as `load_base_model` does (fp32 / bf16 / 4-bit), with the seq2seq auto class. A combination the libraries can't do fails with their own error |
| H6 | Keys a seq2seq schedule may want that `train` lacks: `adam_beta2`, `group_by_length`, `max_grad_norm` | (a) add them as optional keys (unset = the Trainer's default), read by `trainer_args` for every kind; (b) leave them out for now | **Decided: (b), none added.** |

Other config points, no decision needed:

- **`decode`** keeps its meaning: `max_length` truncates the source (the prompt, for SFT), the rest is passed to `generate`.
- **`conf/train/seq2seq_scratch.yaml`** and **`seq2seq_finetune.yaml`** are generic starting points, not tuned to any dataset;
  experiments override them. Scratch: the usual Transformer schedule (learning rate 5e-4, `inverse_sqrt` with warmup, label
  smoothing 0.1), long runs with early stopping on dev BLEU. Fine-tune: a small learning rate (2e-5), linear schedule, short
  runs. Values to check before relying on them.
- **Seed**: a from-scratch model is built before the Trainer seeds anything, so `train_seq2seq.py` calls `set_seed(train.seed)`
  first; otherwise two runs with the same seed start from different weights.
- The schema stays types only; every new key is read by code.

### 4. Where the code branches

- **`mt_model`**: `load_base_model` and `load_trained_model` call `seq2seq_model.load_model` when `cfg.seq2seq` is set, else
  run as now. `inference_on_eval_data` calls `seq2seq_model.generate` when `model.config.is_encoder_decoder`. So
  `decode_test_sets`, the MT callback and `inf_translation.py` work for both without changes, and test files and scores are
  made by the same code.
- **`seq2seq_model`**: the shared part loads the model (pretrained: `AutoModelForSeq2SeqLM.from_pretrained`; scratch:
  `from_config(AutoConfig.from_pretrained(checkpoint))`) and the tokenizer, and picks the family by `model_type`. A family
  is a small class with these methods; `FAMILIES = {"marian": Marian, "m2m_100": M2M100}`, no registry:

  | Method | `marian` | `m2m100` (M2M100 and NLLB) |
  |---|---|---|
  | `check(cfg, model_config)` | no `src_lang`; `tgt_lang` only for multilingual checkpoints | both languages set |
  | `prepare(tokenizer, model, cfg)`, once at load | nothing | `src_lang`, `tgt_lang` on the tokenizer; `forced_bos_token_id` (the target code's id) in `model.generation_config` |
  | `source_prefix(cfg)` | `">>tgt<< "` if `tgt_lang`, else `""` | `""` |
  | `encode(batch, tokenizer, cfg)` | prefix + source; labels with `text_target` | source and labels with `text_target` (F9) |

  Because the languages are set once at load, generation needs no extra arguments, and the source prefix travels through
  the `instruction_prefix` argument `inference_on_eval_data` already has: `decode_test_sets` and the MT callback pass
  `cfg.instruction` for SFT and `source_prefix(cfg)` for seq2seq. No new argument in the shared decoding code.
  Batching (`DataCollatorForSeq2Seq`), generation and decoding to text are shared. Whisper/SeamlessM4T later: their `encode`
  reads audio into `input_features`, their `prepare` sets the language; the loop doesn't change.
- **`train_seq2seq.py`** uses `transformers.Trainer`, not `Seq2SeqTrainer`: the latter only adds generation inside
  `evaluate`, which the MT callback already does.
- **Precision**: fp32 weights with bf16 autocast, by `load_base_model`'s card rule, as a full SFT fine-tune. Memory for a full
  fine-tune is about 16 bytes a parameter plus activations (418M and 600M fit one A100; 1.3B about 21 GB plus activations);
  `tools/inspect_model.py` should report it for seq2seq checkpoints too (group C).

## Risks

| # | Risk | What we do |
|---|---|---|
| R1 | A checkpoint's files or tokenizer don't load as expected in transformers 5 (old weight files, tokenizer changes in v5) | Group A, first: zero-shot decoding of made-up sentences with all three |
| R2 | The `mt_model` branch changes SFT decoding by mistake | The branch is on `is_encoder_decoder` only; `test_mt_model.py`, `test_sft_translation.py` pass; a GPU check decodes the same test file with a causal LM before and after the change and compares the files |
| R3 | The language code ends up elsewhere in the labels than the model was pretrained with (NLLB's legacy mode, F9): fine-tuning gets worse without an error | Test on made-up text: the label ids start with the target code, as the ids generation produces do |
| R4 | A wrong or missing `forced_bos_token_id`: the model writes another language, and only BLEU shows it | Test: one made-up source with two target languages gives two different outputs, each starting with its code |
| R5 | A low score from a from-scratch run can be a bug or the user's settings; the two look alike | Controls through the same code: the checkpoints zero-shot and fine-tuned. On made-up data, a from-scratch model must learn the training pairs exactly (group D) |
| R6 | Wrong special ids (decoder start, eos, pad) give empty or endless output without an error | `build_model`'s id log; the group D test checks hypothesis lengths |
| R7 | The best-checkpoint reload loads nothing (as for Qwen3.5, decisions.md 2026-11-05) | `train` already reloads full weights itself; `model_dev_check` measures it in every run |
| R8 | The Trainer batches by sentences, not tokens, so memory and speed vary with sentence length | Truncation at `seq2seq.max_length`, with a count of the lines it cuts in the log; no new train keys (H6) |
| R9 | A pretrained checkpoint may have seen the test data in its training (TED is a common source), so its zero-shot score may be high for that reason | The zero-shot runs check the inference and scoring path; said next to the numbers |

## Work order

Letters become the `todo.md` groups.

- **A. The three checkpoints in 5.18, on a GPU node** (a short script, made-up sentences): load, decode zero-shot; build from
  config with random weights; a few hundred steps on made-up pairs; save and reload with the same output; LoRA wraps the
  expected modules; R3's and R4's checks for M2M100 and NLLB. Decides R1.
- **B. Config and launching**: schema (§3), `conf/` options, `grid.py`, `launch.sh`/`job.sh`. Tests without torch in
  `test_grid.py`: compose, kinds refuse each other, family rules from a `config.json`, forced
  train keys, `inf` of a scratch experiment refused. Existing tests pass unchanged.
- **C. Model code**: `seq2seq_model.py` with both families, the `mt_model` branch, `train_common` parameters, `inspect_model.py`.
  R2's check.
- **D. Training**: `train_seq2seq.py`. GPU test on made-up data, for each family: learns the pairs exactly, resume continues
  from the right step, the reloaded `model/` decodes as at the end of training.
- **E. Inference and merge**: `launch.sh inf` on a trained run and on a checkpoint; training's and inference's test files are
  identical. `launch.sh merge` on a small LoRA run from group D (made-up data): `model_merged/` is written, and decoding it
  gives the same test file as decoding the adapter.
- **F. `run_status.py`**: the third kind, with its test.
- **G. TED de-en example**: `dataset.yaml`, one experiment per family and init, first runs. Results in an `analysis/` summary.
- **H. Cleanup and docs**: old recipes removed, README section (with licenses), CLAUDE.md, decisions.md (why seq2seq lives in
  the SFT branch; one block, family from the checkpoint).

## Out of scope

Speech models, audio data, cascades; multi-GPU; other tokenizers or architectures;
checkpoint averaging.
