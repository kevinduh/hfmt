# 20_seq2seq: todo

From `plan.md` (v3, final). "[cluster]" = needs a GPU: run on the developer's parked H200 jobs (1507796, 1507794) with
`srun --jobid=<id> --overlap -c 8`, outputs under `/expscratch` (the node doesn't see `/tmp`). Nothing heavy on the login node.
Tests use made-up sentences only and send nothing to W&B. This feature stays lightweight: no checks or tests for peft
combinations the user chooses (plan H5).

Order: A first (its findings can change C). B needs nothing; C needs B; D needs C; E needs D; F needs B; G needs D and E;
H last.

## A. The three checkpoints in transformers 5.18 (plan R1, R3, R4, F8 to F10)

Not product code: `features/20_seq2seq/check_checkpoints.py <marian|m2m100|nllb> <out>`, run in `hfmt-core-tfmr-5.18` on
both parked H200s (2026-12-31; 26, 36 and 51 s). Logs and `results.json` in `outputs/p20_check/` (gitignored); the
trained models were deleted.

- [x] Load `Helsinki-NLP/opus-mt-de-en`, `facebook/m2m100_418M`, `facebook/nllb-200-distilled-600M` (model + tokenizer); note
      each one's weight file format, `model_type`, `max_position_embeddings`, vocabulary size, special ids.
- [x] Zero-shot de -> en on 5 made-up German sentences, greedy and beam 5 (M2M100/NLLB with `src_lang`/`tgt_lang` and
      `forced_bos_token_id`).
- [x] Build each from its config with random weights (`from_config`, after `set_seed`).
- [x] 200 steps of each (pretrained start; opus-mt also from scratch) on 64 made-up pairs with `Trainer` and
      `DataCollatorForSeq2Seq`; save, reload, decode again.
- [x] LoRA (`TaskType.SEQ_2_SEQ_LM`, `target_modules: [q_proj, v_proj]`) on each.
- [x] Write the findings into this group (numbers only), and change C's items if they call for it. Nothing in C changes.

Findings:

| | opus-mt-de-en | m2m100_418M | nllb-200-distilled-600M |
|---|---|---|---|
| Classes | `MarianMTModel`, `MarianTokenizer` | `M2M100ForConditionalGeneration`, `M2M100Tokenizer` | `M2M100ForConditionalGeneration`, `NllbTokenizer` |
| `model_type` | `marian` | `m2m_100` | `m2m_100` |
| Weights loaded from | `pytorch_model.bin` | `pytorch_model.bin` | `pytorch_model.bin` |
| Parameters | 74,410,496 | 483,905,536 | 615,073,792 |
| Layers, `d_model` | 6+6, 512 | 12+12, 1024 | 12+12, 1024 |
| `max_position_embeddings` | 512 | 1024 | 1024 |
| `vocab_size` / `len(tokenizer)` | 58,101 / 58,101 | 128,112 / 128,104 | 256,206 / 256,204 |
| pad / eos / decoder start | 58100 / 0 / 58100 | 1 / 2 / 2 | 1 / 2 / 2 |
| Target code id (`en` / `eng_Latn`) | none | 128022 (`__en__`) | 256047 |
| Random-init loss vs ln(vocab) | 11.00 vs 10.97 | 12.00 vs 11.76 | 12.76 vs 12.45 |
| Pretrained loss on the made-up pairs | 0.38 | 0.82 | 0.74 |
| LoRA `q_proj`/`v_proj` wrapped | 18/18 | 36/36 | 36/36 |

- `generation_config.forced_bos_token_id` is unset in all three downloaded checkpoints: without our `prepare`, M2M100 and
  NLLB wouldn't know the target language. Set in `generation_config`, it survives `save_pretrained` and decoding without the
  argument gives the same output as with it (both m2m_100 checkpoints).
- `len(tokenizer)` is a few ids below `vocab_size` for M2M100 and NLLB: the embedding matrix is larger than the tokenizer,
  which is harmless (no id above `len(tokenizer)` is produced by the tokenizer).
- Training from scratch (opus-mt, 200 steps, learning rate 5e-4) went from 6.79 to 0.001 loss and then translated the
  made-up training pairs correctly.

**Done when**
- [x] [cluster] Zero-shot outputs are English and plausible for all three (read by eye: made-up input); a control with
      `tgt_lang=fra_Latn` / `fr` gives a different output whose first generated token is the French code (R4).
- [x] [cluster] The label ids of a made-up pair start with the target code and end with eos for M2M100 and NLLB, and equal the
      ids generation starts with after the decoder start token (R3); Marian labels have no language token and end with eos.
- [x] [cluster] A random-init model's first training loss is within 0.5 of ln(vocabulary size), computed by hand from the sizes
      noted above (about 10.97 for 58,101 tokens); the pretrained start's is far below it.
- [x] [cluster] After training, the reloaded model gives exactly the same outputs as before saving (13 of 13, all three).
- [x] [cluster] LoRA wraps `q_proj` and `v_proj` once per attention block, a count computed by hand from each config's layer
      numbers (encoder self-attention + decoder self- and cross-attention: 18 each for 6+6 layers, 36 for 12+12).

## B. Config and launching (plan §1, §3, F6)

- [x] `hydra_config.py`: `Seq2SeqConfig` (`init`, `max_length`, `src_lang`, `tgt_lang`; types only); `Config.seq2seq:
      Optional[...] = None`; `instruction: Optional[str] = None`. Docstrings say what each key means for which kind.
- [x] `check_config`: `instruction` required for SFT and CPT, refused for seq2seq (H4); `init` is `scratch` or `pretrained`;
      `max_length` > 0.
- [x] `SEQ2SEQ_FORCED_TRAIN` (`completion_only_loss: false`, `packing: false`) next to `CPT_FORCED_TRAIN`; one function applies
      whichever the config's kind needs (`apply_cpt_overrides` became `apply_forced_train`, with `FORCED_TRAIN` by kind and
      `config_kind(cfg)`; callers in `grid.py`, `cpt_monotext_bitext.py` and `test_grid.py` follow).
- [x] `conf/seq2seq/default.yaml` (`init: pretrained`, `max_length: 256`, no languages); `conf/train/seq2seq_scratch.yaml` and
      `conf/train/seq2seq_finetune.yaml` (plan §3, generic starting points; `metric_for_best_model: eval_sp_bleu`). Short headers.
- [x] Family rules without torch: `seq2seq_model.FAMILIES` keyed by `model_type`, each with `check(cfg, model_config)`; heavy
      imports inside functions, so `grid.py` can import it. An unknown `model_type` lists the known ones.
- [x] `grid.py`: kind `train_seq2seq` (`--train_seq2seq` -> `main_sft(kind="train_seq2seq")`); `_check_kind` for three kinds;
      resume prints `KIND=train_seq2seq_resume`; command-line overrides of forced keys refused, as for CPT; the checkpoint's
      `config.json` read with `huggingface_hub` (a local folder or the Hub) and the family's `check` run; `max_length` at most
      `max_position_embeddings`; `--inf` of an experiment with `init: scratch` refused.
- [x] `egs/launch.sh`: kind `train_seq2seq` (usage and header comment). `egs/job.sh`: `train_seq2seq` and
      `train_seq2seq_resume` run `hfmt.train_seq2seq` (resume with `HFMT_SFT_RESUME=1`); a requeued task resumes, as sft and cpt.
- [x] `.gitignore`: `egs/**/seq2seq_*.yaml`, as for `sft_*`.
- Found while building: in an experiment's defaults, `- seq2seq: default` must come before the `override` lines (Hydra:
  "Overrides must be at the end of the defaults list"), as `- cpt:` does; the plan's example is fixed.

**Done when**
- [x] `test_grid.py` passes (53: the 43 before + 10 new) with new cases, using local checkpoint folders that hold only a hand-written `config.json` (no
      network): a seq2seq experiment composes and saves; sft, cpt and train_seq2seq each refuse the other two kinds' configs;
      an SFT config without `instruction` and a seq2seq config with one are refused; an `m2m_100` checkpoint without languages
      and a `max_length` of 2,000 for 1,024 positions are refused, a valid one passes; an unknown `model_type` is refused;
      `train.packing=true` on the command line is refused; the saved config has both forced keys false; `--inf` of a scratch
      experiment is refused, of a pretrained one passes; a seq2seq `run_config.yaml` resumes with `KIND=train_seq2seq_resume`.
- [x] `test_run_status.py` passes unchanged.
- [x] Control: `DRYRUN=1 bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml` and the same for a CPT experiment write
      `run_config.yaml` files identical to those written before the change (saved first; only `git_rev` may differ).
      Result: identical except `git_rev`, `output_root` (a different folder on purpose) and one new line `seq2seq: null`,
      as `cpt: null` was added in 16_cpt; `instruction` is saved as before.
- [x] `DRYRUN=1 bash egs/launch.sh train_seq2seq <experiment>` on a Hub checkpoint prints `sbatch ... egs/job.sh train_seq2seq ...`.
      (NLLB: `config.json` read from the Hub; without `tgt_lang` refused; opus-mt with `max_length=600` refused, 512
      positions; `launch.sh sft` on it refused with "use launch.sh train_seq2seq".)

## C. Model code (plan §4, R2)

- [x] `seq2seq_model.py`: `load_model(cfg, device)`: pretrained with `AutoModelForSeq2SeqLM.from_pretrained`, scratch with
      `from_config` after `set_seed(cfg.train.seed)`; dtype and 4-bit loading by `peft.mode`, as `load_base_model` does.
- [x] Families `Marian` and `M2M100`: `prepare` (once at load: tokenizer languages, `forced_bos_token_id` in
      `model.generation_config`), `source_prefix`, `encode` (truncation at `seq2seq.max_length`).
- [x] Shared `generate` for a batch: right padding, `decode.max_length` truncation of the source, the whole output decoded,
      `skip_special_tokens`.
- [x] `mt_model`: `load_base_model`, `load_trained_model` (full: the seq2seq auto class; lora/qlora: adapter on the seq2seq base)
      hand seq2seq configs to `seq2seq_model`; `load_tokenizer` gets an optional config to run `prepare`;
      `inference_on_eval_data` branches on `model.config.is_encoder_decoder`; `decode_test_sets` passes `source_prefix(cfg)` for
      seq2seq and `cfg.instruction` otherwise.
- [x] `train_common`: `build_model` takes the PEFT task type from the config; `trainer_args` takes the arguments class
      (`SFTConfig` by default, so SFT and CPT calls don't change).
- [x] `tools/inspect_model.py`: builds encoder-decoder checkpoints with the seq2seq auto class; skips the memory estimate and
      config highlights for them (their formulas assume decoder-only attributes); the template section says "no chat template".
- Also: `inf_translation.py` passes the config to `load_tokenizer`, so a seq2seq tokenizer gets its languages; a language
  code the tokenizer doesn't know is an error at job start (`seq2seq_model.language_id`); sources are cut at the smaller of
  `decode.max_length` and the model's positions (Marian's position table ends at 512). With `init: scratch` and qlora,
  the 4-bit settings can't apply to a model built from its config: a warning in the log, no check (plan H5).

**Done when**
- [x] [cluster] `test_mt_model.py` (2) and `test_sft_translation.py` (6) pass unchanged.
- [x] [cluster] New `hfmt/test_seq2seq_model.py` passes (6): for each family, encoded made-up pairs have the ids A found (language
      codes where expected, eos last); `prepare` sets `forced_bos_token_id` to the id of `eng_Latn` / `__en__`;
      `source_prefix` is `">>eng<< "` for a Marian config with `tgt_lang: eng` and `""` otherwise; scratch weights differ from
      pretrained ones with the same shapes; `peft.mode` full loads fp32, lora bf16.
- [x] [cluster] Control for R2: a small causal LM decodes the same made-up test file through `launch.sh inf` before and after
      the change (the old code from a worktree of `main`); `test1.pred.trg` and `scores.json` are byte-identical.
      Done with `check_causal_decoding.py` (`decode_test_sets` directly, Qwen2.5-0.5B-Instruct bf16, 8 made-up French
      sentences), once with `git archive HEAD` (a154daa) and once with the working tree: `test1.pred.trg` byte-identical;
      `scores.json` identical except the two file paths (the runs used two folders), scores 43.87 / 47.05 / 75.27 / 51.85 both.
- [x] [cluster] `tools/inspect_model.py` runs on opus-mt-de-en and a causal checkpoint; the causal one's output is unchanged
      (Qwen2.5-0.5B-Instruct, old and new script: identical apart from timings). For opus-mt it lists 18 each of
      `q_proj`, `k_proj`, `v_proj`, `out_proj` and says the memory estimate isn't computed for encoder-decoder models.

## D. Training script (plan §2, §4, R5 to R8)

- [x] `hfmt/train_seq2seq.py` (replaces the old file): Hydra main as `sft_translation.py`; forced train keys applied again;
      `set_seed`; pairs loaded as in SFT; `encode` with a logged count of lines cut by `max_length`; `Trainer` with
      `TrainingArguments` and `DataCollatorForSeq2Seq`; `inspect_first_batch`; `make_mt_callback` with the source prefix;
      `train` (resume); `save_model`; `model_dev_check`; test decoding; W&B numbers only through `init_wandb`.
      Seeds: the Trainer seeds from `train.seed`; scratch weights are seeded in `seq2seq_model.load_model`.
      Found by the first GPU run: with label smoothing the Trainer takes `labels` out of the batch before the forward
      pass, and M2M100/NLLB (no `prepare_decoder_input_ids_from_labels`, unlike Marian) then get no decoder input
      ("You cannot specify both decoder_input_ids and decoder_inputs_embeds"). `seq2seq_model.collator` adds
      `decoder_input_ids` for them; `test_collator_gives_the_models_own_decoder_inputs` checks they equal the model's
      own `shift_tokens_right` and give the same loss.
- [x] Made-up check experiment in `features/20_seq2seq/check/` (its own `dataset.yaml`, 200 made-up pairs; dev = the training
      pairs, so a model that learned them scores 100).
      Done as a generator instead: `features/20_seq2seq/make_check_data.py <folder>` writes the 200 pairs, a `dataset.yaml`
      with absolute paths and three experiments (marian scratch, nllb full, m2m100 lora) outside version control
      (used: `outputs/p20_d/`).

**Done when**
- [x] [cluster] opus-mt from scratch on the made-up set reaches dev `sp_bleu` 100 and `model_dev_check: ok`; hypotheses have
      the references' lengths (R6).
      1500 steps: dev and test `sp_bleu` 100 from step 250 on, `model/` = step 250, `model_dev_check: ok`; all 200 test
      hypotheses equal the references.
- [x] [cluster] NLLB and M2M100 fine-tuned (pretrained) on the made-up set: dev BLEU rises above their zero-shot score on it;
      `model_dev_check: ok`; `training_info.yaml`'s step is the best dev BLEU step in `trainer_state.json`.
      Zero-shot NLLB (`launch.sh inf` of the experiment) on the test file: `sp_bleu` 44.70. After 200 steps, NLLB full and
      M2M100 LoRA (1,179,648 trainable parameters): 100 at every evaluation; `model/` = step 50 = `best_global_step`;
      `model_dev_check: ok`; forced_bos 256047 / 128022 in the logs.
- [x] [cluster] Resume: a run stopped after its first checkpoint and launched again from `run_config.yaml` continues from that
      step, ends at `max_steps`, and its `log_history` has no step twice.
      Stopped during step 300 (checkpoints 100-300, no `model/`); the relaunch logged "Resume ... True", loaded
      `checkpoint-300`, evaluated step 400 only and ended at 400; loss steps 50..400 and eval steps 100..400 each once.
- [x] [cluster] The same config run twice from scratch gives the same loss at step 10 (seed, plan §3).
      Both 8.155 at step 10, eval_loss 6.948431968688965 at step 20.
- [x] [cluster] W&B check: one run with `WANDB_MODE=offline` and a made-up marker word in the training pairs; the marker is not
      in the run's `wandb/` folder.
      The marker is in 5 local files (log, predictions) and in none of the 36 under `wandb/`; the offline run holds
      `test/test1/sp_bleu`, `dev/model/sp_bleu` and `eval/loss`, no `output.log`, no source or target words.
- [x] The check runs' folders are deleted afterwards, except the one E needs.
      Kept for E: `outputs/p20_d/outputs/seq2seq_nllb_finetune` (with its zero-shot `base_ckpt_inf/`) and
      `seq2seq_m2m100_lora`, their `checkpoint-*` folders removed.

## E. Inference and merge (plan §1, Q5)

- [x] Nothing new to build if C is right: `launch.sh inf` and `launch.sh merge` go through `mt_model`. Confirmed: no code changed in E.

**Done when**
- [x] [cluster] `launch.sh inf <run>/run_config.yaml` on a D run: `test1.pred.trg` and `scores.json` identical to training's.
      Both kept D runs (NLLB full, M2M100 LoRA): both files byte-identical (`cmp`).
- [x] [cluster] `launch.sh inf` of the NLLB experiment yaml decodes the checkpoint zero-shot into `base_ckpt_inf/<inf_name>/`;
      its scores equal A's zero-shot run on the same made-up file.
      Decoded on a second made-up file (`outputs/p20_d/data/unseen.{de,en}`, 8 sentences, not in training; its first two are
      A's): the first two lines equal A's zero-shot output exactly ("The house is very old.", "My sister drinks coffee
      every morning.").
- [x] [cluster] A LoRA run from D (made-up data), then `launch.sh merge`: `model_merged/` is written; an experiment with it as
      `checkpoint` decodes the test file to the same lines as the adapter did (if not, the differing lines are counted and
      explained; bf16 rounding is the expected cause).
      `model_merged/` holds weights, tokenizer, `merge_info.yaml` (warning null) and `forced_bos_token_id` 128022. As
      `checkpoint` of the experiment (`peft=full_finetune run_name=m2m_merged`): 0 differing lines against the adapter,
      on the training test file (both `sp_bleu` 100) and on the unseen file, where the output isn't perfect (both
      `sp_bleu` 45.70, chrF 67.93), so the comparison can fail there.

## F. `tools/run_status.py` (plan F7)

- [x] Kind `train_seq2seq` from an experiment's defaults (`seq2seq`) and from a saved config's `seq2seq` block; seq2seq runs
      decode, so `has_test` as for SFT; fix commands use `launch.sh train_seq2seq`.

**Done when**
- [x] `test_run_status.py` passes with new cases: made-up seq2seq run folders in the interrupted, no-inference and done states
      get the expected state and a `train_seq2seq` command; an unlaunched seq2seq experiment is listed with it.
      `test_seq2seq_runs`: finished, no_inference, interrupted and failed seq2seq folders get their states, `has_test`,
      and `launch.sh train_seq2seq` / `launch.sh inf` / `job.sh train_seq2seq` commands; a seq2seq experiment yaml
      is kind `train_seq2seq` beside an SFT one, and `main` lists both never-launched ones with their own command.
      27 passed (26 before). On the real D runs (`outputs/p20_d/outputs`): both `finished`, MATCH yes, and the
      deleted Marian run's experiment listed as `bash egs/launch.sh train_seq2seq ...`.

## G. TED de-en example (plan "What we know already", Q1, Q2)

- [x] `egs/tedtalks/de-en/dataset.yaml`: `ted_train_en-de.{de,en}.sent` train, `ted_dev_en-de` dev, `ted_test1_en-de` test;
      de -> en. `local_setting.sh.example`.
- [x] Experiments: `seq2seq_opus_mt_scratch.yaml`, `seq2seq_opus_mt_finetune.yaml`, `seq2seq_m2m100_finetune.yaml`,
      `seq2seq_nllb_finetune.yaml` (short headers; `git add -f` the ones to keep).
      All four compose (`DRYRUN=1 launch.sh train_seq2seq`), as do the three zero-shot `launch.sh inf`; all six data files
      exist; `launch.sh sft` refuses them.
      Timing runs (300 steps each, W&B off, one H200, deleted afterwards), to size `slurm.time`:

      | | steps/s (batch) | 5,000 / 50,000 steps | dev decode (1,958) | test BLEU at 300 steps | hyp/ref words |
      |---|---|---|---|---|---|
      | opus-mt scratch | 1.79 (128) | 7.8 h for 50,000 | ~40 s | 0.0 (warmup is 4,000) | 0.07 |
      | opus-mt fine-tune | 3.88 (32) | 21 min | ~40 s | 43.23 | 0.97 |
      | M2M100 fine-tune | 1.84 (32) | 45 min | ~55 s | 37.59 | 0.99 |
      | NLLB fine-tune | 1.73 (32) | 48 min | ~55 s | 44.40 | 0.99 |

      The scratch run doesn't fit the default `slurm.time` 4:00:00 (about 8.5 h on an H200 with 50 dev decodes, more
      on an A100); launch it with a longer `slurm.time`. The fine-tunes fit.
- [ ] Zero-shot `launch.sh inf` of the three pretrained experiments; the four trainings.
- [ ] `analysis/<date>_tedtalks_de-en_seq2seq/summary.md`: runs, settings, scores table (numbers only), with R9's note next to
      the zero-shot scores.

**Done when**
- [x] [cluster] The training logs show 152,606 training, 1,958 dev pairs; `scores.json` has 1,982 test lines scored.
      Seen in the timing runs: 152,606 / 1,958 in all four logs (M2M100 cuts 2 training pairs at 256 tokens, the others
      none); 1,982 lines in each `test1.pred.trg`. To look at again in the real runs.
- [ ] [cluster] Every run ends with `model_dev_check: ok` and a `scores.json`; no TER above 100, and hypothesis lengths within
      20 % of the references' (read before writing the summary).
- [ ] [cluster] `run_status.py egs/tedtalks/de-en/outputs` shows every run with its state and scores.

## H. Cleanup and docs

- [x] Remove `egs/translation/train_seq2seq_{marian,t5}.sh`.
- [x] README: section on seq2seq training (commands, the `seq2seq` block, families from `model_type`, language codes per
      family, licenses to check), the option list of "Running SFT experiments" updated, the `hfmt-core-tfmr-5.8` row no longer
      names `egs/translation/`.
- [x] CLAUDE.md: project tree (`train_seq2seq.py`, `seq2seq_model.py`), a "Seq2seq" convention bullet, the recipe-driven
      bullet without `train_seq2seq.py`.
- [x] `decisions.md`: seq2seq lives in the SFT branch; one `seq2seq` block, family from the checkpoint; `instruction` optional.

**Done when**
- [x] `grep -rn "egs/translation\|train_seq2seq_t5" --exclude-dir=features --exclude-dir=env .` finds nothing.
      Apart from the new `decisions.md` entry, which records the removal.
- [x] The README's commands work as written with `DRYRUN=1`.
      The three commands of "Seq2seq training" (with an `output_root` elsewhere, deleted after): both launches print
      their `sbatch` line, `slurm.time=24:00:00` reaches it; `inf` of the scratch experiment is refused as the README says.
- [x] All core tests pass once more at the end: `test_grid.py`, `test_run_status.py`, and [cluster] `test_mt_model.py`,
      `test_sft_translation.py`, `test_seq2seq_model.py`.
      53, 27 and (`test_cpt_monotext_bitext.py`) 6 on the login node; 2, 6 and 7 on an H200.
