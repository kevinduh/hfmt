# Decisions

Important, non-obvious decisions and their context, in chronological order. Update infrequently.
Headings are `## YYYY-MM-DD: title (feature directory, if any)`. The decisions of the first Hydra
integration (features 00–07, branch `hydra2`), superseded by the 2026-10-17 rebuild, are in
`decisions_hydra2.md`.

---

## 2026-10-17: Hydra redone from scratch: sbatch launcher, run_name folders, saved configs (08_hydra_redo)

**Decision:** On branch `hydra3` (from `main`), the SFT workflow's Hydra integration was rebuilt
in one feature, using the lessons of features 00–07 (branch `hydra2`; their decisions are kept in
`decisions_hydra2.md`). Those entries are **superseded** where they conflict: submitit and `--multirun` (00, 02),
run labels from `override_dirname` and the `hfmt_runlabel` resolver (03, 05), the
`hydra.searchpath` + nested-group selector and the sweep probe (04), and the `dataset.yaml`
template filled in by code (06). Feature 07's two kinds of experiment are kept.

- **Launch: `egs/sft.sh` → `hfmt/grid.py` → `sbatch --array` of `egs/job.sh`; no submitit.** The
  submitit launcher forced `--multirun` for every run, which caused the plain-run/sweep special
  cases, a login process that blocks until all jobs finish, at least three compositions per job,
  and `main` being pickled by value from `__main__` (so module code didn't re-run on the node,
  which hydra2's comments misdescribed). Now `grid.py` expands the grid on the login node with
  Hydra's own `BasicSweeper.split_arguments` (same rules as before: file axes + command-line
  comma lists, a single value pins), and each job is a plain single Hydra run. `LOCAL=1` runs
  the same jobs locally. Given up: submitit's results collection and resubmit-on-preemption.
  `grid.py` uses Hydra internals (`OverridesParser`, `BasicSweeper`); `hfmt/test_grid.py`
  covers it.
- **Every job's config is composed before submitting and saved fully resolved** as
  `<run folder>/run_config.yaml` (with `git_rev`). Typos and bad grid values fail on the login
  node; queued jobs run exactly the validated config even if the yaml sources are edited; a
  finished job can be re-run from its folder. Named `run_config.yaml`, not `config.yaml`: with
  `--config-dir <job dir> --config-name config`, Hydra silently loads `conf/config.yaml`
  instead (tested), so `sft.sh` also refuses experiments named `config.yaml`.
- **Run identity is just `run_name`** (required in the experiment yaml). Folders are
  `<output_root>/<run_name>` for one job and `<run_name>-<idx>` for a grid (suffix by job count),
  with `output_root` defaulting to `<experiment folder>/outputs`; the W&B run name is the folder
  name and the group is `run_name`. No timestamps: re-using a folder (e.g. continuing chosen grid
  jobs longer) only warns; changing `run_name` when a grid's shape changes is the user's
  responsibility. Hyperparameters are compared via W&B config and the saved configs, not names.
  This removed all of hydra2's label code, whose weakness was that Hydra can't tell a swept axis
  from any other override (a one-job run with an override was treated as a sweep).
- **Experiment file is Hydra's primary config** (`--config-dir <its folder> --config-name
  <stem>`); its defaults start with `- config` and `- dataset`. No searchpath, `@package
  _global_` or `+group=` selector. `dataset.yaml` (one per folder, not sweepable) is a Hydra
  config with `${data.*}` paths, replacing the template code and `dataset_dir`/`dataset_file`.
- **Every schema field is read by code.** hydra2 validated fields that nothing read
  (`lora.enabled`, `basemodel.dtype`, `bnb_4bit_compute_dtype`), so setting them silently did
  nothing. Fine-tuning modes (`train.finetune_mode: qlora|lora|full`) were ported from hydra2 as
  is; the `slurm:` block and `output_root` are read by `grid.py`.
- **W&B console capture is off.** Found while checking W&B calls: by default W&B uploads the
  run's stdout/stderr as `output.log`, which contained example text (a training example,
  decoded training batches) on hydra2 runs, and would on `main`'s `report_to="wandb"` runs too.
  `WANDB_CONSOLE=off` + `Settings(console="off")`; noted in CLAUDE.md.
- **Scope.** Only `sft_translation.py` uses Hydra; `inf_translation.py` and the other recipes keep
  their command-line arguments. Hydra inference from a saved job config is the planned next
  feature (09). Resume-from-checkpoint is deferred.

---

## 2026-10-18: Types-only schema, peft group, local data location, Hydra inference (09_hydra_detailed_reorg)

**Decision:** Each config key has exactly one home, and the code is split so training and
inference share model handling.

- **The schema holds types only, no default values.** Every value field in `hfmt/hydra_config.py`
  is `MISSING`; optional blocks and keys are `Optional[...] = None` (absent). Every default lives in
  exactly one yaml: `conf/config.yaml` (defaults list; project-wide `slurm`, `wandb`, `inf_name`),
  `conf/<group>/<option>.yaml` (`train`, `peft`, `decode`), or the experiment folder. 08 gave every
  field a default *and* repeated most of them in `conf/`, so there were two sources of truth, and a
  yaml quietly overrode a misleading dataclass default. Now a key that no yaml sets fails in
  `grid.py`. Cost: default values are read in `conf/`, not in the schema.
- **`peft` is both the group and the key.** `peft/{qlora_default,lora_default,full_finetune}` set
  `peft.mode` plus optional `peft.lora` / `peft.quant` blocks (a full fine-tune has neither);
  `check_config` rejects a mode that disagrees with the blocks. This replaces the `basemodel` and
  `lora` groups and `train.finetune_mode`. The alternative (keep old key paths, `@package
  _global_` option files writing into three nodes) was rejected because the group name would no
  longer match a key. `checkpoint` and `instruction` became top-level experiment keys;
  `load_in_4bit` was kept, in `peft.quant`. Sweep/override keys changed (`lora.lora_r` →
  `peft.lora.lora_r`); 08 saved configs no longer validate and were deleted, not migrated.
- **Data location is a per-folder, untracked `local_setting.sh`** (`export HFMT_DATA_ROOT=...`),
  sourced by `egs/launch.sh sft` after unsetting the variable; `dataset.yaml` reads
  `${oc.env:HFMT_DATA_ROOT}` and also holds `src`/`trg` (fixed per folder, the same on every
  machine, so tracked). A single machine-wide data variable and an untracked Hydra paths group were
  considered; the per-folder file keeps tracked yamls generic and switches automatically with the
  experiment folder. Only needed at launch: saved configs hold resolved paths. `data_root/src/trg`
  are optional, so a dataset yaml may list absolute paths instead.
- **Inference runs on a trained run folder's saved config**, one folder per call:
  `egs/launch.sh inf <run folder>/run_config.yaml [overrides]` → `grid.py --inf` checks it and
  saves `<run folder>/inf/<inf_name>/inf_config.yaml` (with `model_dir`), never touching
  `run_config.yaml`. Accepting experiments and sweeps too (mapping them back to run folders) was
  planned and dropped as too much code for a shell loop's worth of convenience. `inf_translation.py`
  moved to Hydra in place; its old argparse CLI (used by the zh-en and synth_lrl recipes) is gone.
  No W&B in inference. One launcher, `egs/launch.sh <sft|inf>`, replaces `egs/sft.sh`; job scripts
  are `egs/sft_job.sh` (was `egs/job.sh`) and `egs/inf_job.sh`.
- **Inference reproduces training's test predictions exactly** (checked on full, lora and qlora:
  0/2000 lines differ). `hfmt/mt_model.py` holds model loading, prompting, decoding and scoring for
  both. Two causes of mismatch were found and fixed: (1) training leaves Accelerate's bf16 autocast
  wrapper on `model.forward` (it patches the model object in place and the Trainer never removes
  it), so full fine-tune test decoding ran under autocast; `sft_translation.py` now calls
  `accelerator.unwrap_model(model, keep_fp32_wrapper=False)` after training, before test decoding
  (dev decoding during training stays bf16). PEFT models were unaffected because
  `PeftModel.generate` bypasses the patched forward. (2) `prepare_model_for_kbit_training` casts a
  qlora base's non-quantized parameters to fp32; inference now applies it too
  (`use_gradient_checkpointing=False`). The model is saved before test decoding so a crash there
  doesn't lose it.

---

## 2026-10-18: Base-model inference, per-file test sets, merging, dev-decoding interval (10_inference_more_options)

**Decision:** Inference, merging and training share one launcher, and the yaml you give it decides
what happens.

- **The yaml kind chooses the model for `launch.sh inf`.** A trained run's `run_config.yaml`
  decodes its `model/` into `<run folder>/inf/<inf_name>/`; an experiment yaml decodes its
  `checkpoint` as downloaded (`model_dir` unset) into `<output_root>/<run_name>/base_ckpt_inf/<inf_name>/`.
  A `peft=none` option was considered: more explicit in saved configs, but it needs its own
  precision rule and training would have to reject it. Instead the experiment's `peft` option sets
  the load precision. The separate `base_ckpt_inf/` folder means zero-shot output can't collide with
  a trained run's `inf/`, so nothing is refused. Sweep experiments and comma lists are refused.
- **Each test file is its own test set.** `data.test` is a `TestSet` (`trg` optional; a `null`
  entry = no reference). `mt_model.decode_test_sets` writes `test<i>.pred.trg` (i from 1, in list
  order, even for one file) and `scores.json` (paths + scores), and both training and inference
  call it, so inference still reproduces training exactly. Train/dev stay concatenated. Named
  test sets in `dataset.yaml` were considered; numbering kept the schema and the
  `'data.test.src=[...]'` override simple. Training now scores its test sets too and puts the
  numbers (no paths) in the W&B summary.
- **Merging goes through Slurm: `launch.sh merge <run>/run_config.yaml`** writes
  `<run>/model_merged/` (bf16 weights, tokenizer, `merge_info.yaml`). QLoRA merges onto the 4-bit
  base dequantized to bf16 (`dequantize()`), i.e. the weights the adapter was trained against,
  with a warning about the 4-bit rounding; merging into the original bf16 base gives better base
  weights but not the evaluated model. Measured: merged vs adapter within ~0.3 BLEU, 10-12% of
  lines differ (bf16 rounding). A second round is just an experiment with
  `checkpoint: <run>/model_merged`; nothing else changed. Training also saves the tokenizer in
  `model/`, so a full fine-tune's `model/` is a checkpoint as is.
- **One job script, `egs/job.sh <sft|inf|merge>`,** replaces `sft_job.sh`/`inf_job.sh` (and a third
  merge script): they differed only in the Python entry point.
- **`train.inference_callback_interval`** (N): the MT callback decodes dev + BLEU every N
  evaluations and at the last step (0 = never); early stopping runs every evaluation. With a
  BLEU-type `metric_for_best_model`, the Trainer checks that metric at *every* evaluation and raises
  if it's missing. So on skipped evaluations the callback runs early stopping first (it finds no
  value and leaves its patience counter alone), then sets a never-best placeholder (±inf) for the
  Trainer's best-checkpoint check. The placeholder never reaches W&B or `log_history`, because
  the Trainer logs eval metrics before callbacks run. Refusing BLEU + N > 1 was the alternative.
- **Saved configs aren't kept backward compatible.** A new required key (here
  `train.inference_callback_interval`) makes older `run_config.yaml` files fail `inf`/`merge`
  checks; the developer chose this over `Optional = None` keys or filling defaults on load.
- `grid.py` was split into `main_sft` / `main_inf` / `main_merge` with step comments, and
  `launch.sh` was commented block by block, since both had become hard to follow.

---

## 2026-10-18: LoRA target modules as explicit lists, short keys, model inspection (11_hydra_lora)

**Decision:** LoRA layers are named, not chosen from presets, and a script shows the names.

- **`peft.lora.target_modules` is a required list of exact module names** (no `null`, no
  `all-linear`). It replaces `lora_target` (`qv | all-linear | attention | mlp`), which
  `sft_translation.py` mapped to names. That mapping was Qwen/Llama-specific and wrong even there:
  `attention` listed `out_proj`, but Qwen's attention output is `o_proj`, so it silently trained only
  q/k/v; `mlp` left out `gate_proj`. PEFT's built-in per-architecture default was rejected as the
  fallback: it exists for qwen2 but not for cohere2 (tiny-aya). Names aren't checked at launch;
  PEFT fails at job start on a name that matches nothing, and training logs what it wrapped.
- **Short keys:** `peft.lora.{r,alpha,dropout,target_modules}` (were `lora_r`, `lora_alpha`,
  `lora_dropout`, `lora_target`); the block is already `peft.lora`. No backward compatibility:
  older run configs and W&B columns keep the old names.
- **`tools/inspect_model.py <checkpoint>`** builds the model on the meta device (no weights, login
  node, seconds) and prints module names, LoRA candidates, parameters, config, chat-template
  overhead and a training memory estimate. The estimate uses fixed, printed equations (weights by
  mode; gradients 4T and AdamW 8T for T trainable parameters; checkpointed activations; logits
  14·b·s·V; CUDA context separately), not fitted; on four A100 runs it was within ±15% of peak
  allocated memory. Peak *reserved* memory, logged before, was 2–4× allocated and grows to fill
  larger GPUs, so training now also logs peak allocated. For large-vocabulary models (tiny-aya,
  262k) the logits term dominates.

---

## 2026-10-19: Resuming a cancelled SFT run (12_resume_sft)

**Decision:** `launch.sh sft <run folder>/run_config.yaml` means *resume*, and nothing else.
It continues a run cancelled midway from its last checkpoint with TRL's `resume_from_checkpoint`,
in the same folder with the same config.

- **What it replaces.** Before this, the same command re-ran the saved config from scratch, with
  any overrides. Without `run_name=` it reused the folder: it overwrote `model/`, the test
  outputs and `run_config.yaml` itself, and started a second W&B run with the same name. With
  `run_name=` it made a new folder.
- **Why the re-run was dropped.** An experiment yaml + overrides does everything it did and more:
  a `run_config.yaml` can't swap config options (its defaults list is only the schema). The only
  thing the re-run gave was reproducing exactly the old values, and `git_rev` plus committed
  yamls cover that.
- **Only `slurm.*` may change** (a bigger GPU after an OOM, a longer time limit). Anything else
  would make the resumed run something other than the cancelled one.
- **The flag is an environment variable** (`job.sh sft_resume` sets `HFMT_SFT_RESUME=1`), not a
  config key. A key would land in `run_config.yaml` and W&B, and need a `+key` override on a
  saved config; resuming is how a job starts, not part of the experiment.
- **Checks before submitting.** `grid.py` refuses:
  - a finished run (`model/`);
  - a run with no checkpoint (TRL itself raises `No valid checkpoint found`, but only after the
    queue wait);
  - an incomplete newest checkpoint. Checkpoints aren't saved atomically, and
    `trainer_state.json` is the last file written.

  A changed `git_rev` only warns.
- **W&B continues the same run** (ID from `wandb/latest-run`, `resume="allow"`). Steps between
  the last checkpoint and the kill are trained and logged again.
- **TRL's defaults kept, to change as little as possible:**
  - callback state isn't restored (`restore_callback_states_from_checkpoint=False`), so the
    early-stopping patience counter restarts at 0. Turning it on would also need our callback's
    `__init__` to take the saved arguments;
  - TRL's `num_tokens` restarts at 0.

  A GPU check against an uninterrupted run matched in steps and LR, and was within noise in losses
  and test BLEU (61.08 vs 61.02).

---

## 2026-11-03: GPU startup race and requeue

**Decision:** `egs/job.sh` waits for its GPU before starting, every sbatch gets `--requeue
--open-mode=append`, and a requeued training task resumes from its last checkpoint.

- **Why.** GPUs in exclusive-process mode (one process per GPU) make tasks that start in the same
  second race for GPUs, and the losers exit at once with "CUDA-capable device(s) is/are busy or
  unavailable", so some tasks of a submission fail and others run. The recommended practice is `%N`
  throttling (already `slurm.array_parallelism`), arrays instead of sbatch loops (already one
  array per launch), and `--requeue`.
- **`--requeue` doesn't retry a failed exit here.** Slurm requeues a task only after a node
  failure, preemption or `scontrol requeue`, never because it exited with an error (it is not
  configured to requeue on exit codes). So the retry is in `job.sh`: up to 6 tries to create a CUDA
  context, 30 s apart, before Python (and the W&B run) starts. `%N` only caps the burst: the first
  N tasks still start together.
- **Requeue resumes training.** A requeued task runs `job.sh` from the top; for `sft` with
  `SLURM_RESTART_COUNT > 0` and a `checkpoint-*` it switches to `sft_resume` (feature 12) instead
  of overwriting its folder from step 0 with a second W&B run. `--open-mode=append` keeps the
  first attempt's log (same job id, same `slurm-*.out`).
- **Hard-coded, not `slurm:` keys:** a new required key would break resume/inf/merge for every
  saved `run_config.yaml`. `tools/run_status.py`'s rerun command adds the same two flags.

---

## 2026-11-05: Full fine-tunes: the best checkpoint is reloaded through `from_pretrained`

**Decision:** for `peft.mode=full`, `sft_translation.py` loads the checkpoint the Trainer is
supposed to reload in place — the best one at the end of training, the last one on resume —
with `mt_model.load_checkpoint_weights`: `from_pretrained` on the CPU, then a strict
`load_state_dict` into the training model. The Trainer's own reload is left in place (harmless).

- **Why.** The Trainer reloads full-model checkpoints with a plain non-strict `load_state_dict`
  (`_load_best_model`, `_load_from_checkpoint`), but `save_pretrained` writes the Hub's weight
  names, which `from_pretrained` converts to the module names on load. For Qwen3.5 they differ
  (`model.language_model.*` vs `model.*`), so no key matched, nothing loaded, and the Trainer only
  warned ("There were missing keys in the checkpoint model loaded"). Every Qwen3.5 full run's
  `model/`, `scores.json` (training's and `launch.sh inf`'s) and `training_info.yaml`
  (`model_global_step`) are therefore the last step, not the best checkpoint: dev
  `metric_for_best_model` 24.74 instead of 34.33 for `sft_full_qwen-3.5-2b_zh-en`, 62.63 instead
  of 65.01 for `sft_full_qwen-3.5-4b_sweep-1`. A resumed full run would have continued from the
  base weights with the checkpoint's optimizer state. LoRA/QLoRA runs reload through PEFT's
  `load_adapter` and were correct. Gemma 3 has a rename too (`language_model.model.*`); a run is
  affected iff its Slurm log has the warning.
- **Why this fix.** `from_pretrained` is the public path that applies the conversion (it is how
  `inf_translation.py` loads `model/` already); `strict=True` turns the next silent mismatch into
  a failed run. Saving checkpoints under module names instead would need Transformers' private
  `_weight_conversions`. Cost: one CPU copy of the weights, as the Trainer's reload already needs.
- **Old runs:** `checkpoint-<best_global_step>/` is kept by `save_total_limit`, so an affected run
  can be decoded without retraining (`checkpoint:` set to that folder, `peft=full_finetune`).
- **Guards added the same day.** (1) Training decodes dev once more with the saved `model/` and
  records `model_dev_scores` and `model_dev_check` in `training_info.yaml`: the measured dev BLEU
  against the MT callback's at `model_global_step` (`DEV_SCORE_TOLERANCE` 1 BLEU: the callback decodes
  under Accelerate's autocast wrapper, the final decode unwrapped). Before, the file asserted what the
  Trainer should have done. A mismatch is logged as an error, not fatal: the weights and scores are
  still written, and the check is what makes them suspect. (2) `tools/run_status.py` searches whole
  training logs for known-bad library warnings (`BAD_WARNINGS`: this reload warning, TRL's prompt-prefix
  mismatch) and prints "Checks failed" with any `MISMATCH`. This bug would have been visible the day it
  first ran.
- **Correction (2026-11-06).** The Trainer's reload is still there, so it still warns in every Qwen3.5
  full run after the fix too: the warning marks an affected run only when `training_info.yaml` has no
  `model_dev_check` (runs from before this fix). The first `_short` runs were flagged by the log scan
  although their dev check was `ok`. `run_status.py` now reports the reload warning only for runs
  without a dev check; for the others, the measured check decides.

---

## 2026-11-07: Prompt rendering: one builder, hardcoded `enable_thinking=False` (13_port_without_translategemma)

**Decision:** causal-LM prompts are built by the single `mt_model.format_input_prompt` (instruction,
newline, source) and every `apply_chat_template` call passes `mt_model.CHAT_TEMPLATE_KWARGS`
(`enable_thinking=False`). The `hydra3-translategemma` branch had a `prompt_format` registry
(`chat` | `translategemma`), a chat-template patch for TranslateGemma and a vision-tower freeze
(`NON_LANGUAGE_MODULES`); this branch ports that work without TranslateGemma support
(`features/13_port_without_translategemma/porting.md`), so none of that exists here.

- **Why hardcode.** Of the two model families kept (Qwen3.5 and Gemma 3), only Qwen3.5 needs anything
  from a prompt format: Qwen3.5-4B's template thinks by default (generation prompt `<think>\n`, so the model writes its
  reasoning as the translation; 0.8B/2B default to off). Off, the generation prompt ends with the empty
  `<think>\n\n</think>\n\n` the training targets start with. Templates without the variable (Gemma)
  ignore it. One constant used by training (TRL's per-example `chat_template_kwargs` column), dev/test
  decoding, inference and `tools/inspect_model.py` keeps every render identical; a schema key that
  every experiment must set bought nothing once there is one format.
- **`processing_class=tokenizer` for the `SFTTrainer`** (kept). Qwen3.5 and Gemma 3 ship a VL
  processor, so without this TRL loads `AutoProcessor`, switches to its multimodal path and rewrites
  the assistant turn until the template rejects it. Passing the tokenizer keeps TRL on the text path
  and reuses one tokenizer object for training and our decoding.
- **No vision-tower freeze.** Qwen3.5 under `AutoModelForCausalLM` has no vision modules. Gemma 3 4B
  (a kept LoRA experiment) does: its tower's `q/k/v_proj` are wrapped by the all-linear adapter too,
  but with no `pixel_values` the tower never runs, so those adapters get no gradient and the result is
  unchanged; only the trainable-parameter count and adapter size grow. Bring back `3743e17` + `9c66f6a`
  from `hydra3-translategemma` if that matters.
- **Saved configs.** `run_config.yaml`s written on `hydra3-translategemma` carry `prompt_format:`,
  which this schema has no key for. Since 2026-11-10 `grid.py` refuses such a file (`RETIRED_KEYS`)
  and prints the `sed` command that removes the line; before, Hydra failed with a struct error.
  (Check removed 2026-11-18: only current configs are used.)

---

## 2026-11-10: Docs and config consolidation

**Decision:** a review of `decisions.md`, `CLAUDE.md` and `README.md` against the repo found stale
statements and duplication; the fixes below change how the docs are organized and which train
schedule is the default. No training behaviour changes: every committed experiment except the two
tutorial files composes to a byte-identical `run_config.yaml` before and after (checked over all 28
experiments).

- **Each document has one job.** README says *how* to use the workflow and is the only place that
  lists the `conf/` options; `CLAUDE.md` holds the rules (confidentiality, workflow, conventions) with
  one-line summaries that point into README; `decisions.md` says *why*. The Inference, Merging, Dev
  decoding and Resume bullets of `CLAUDE.md` had become near-copies of README sections and were cut
  to summaries. The superseded hydra2 history (features 00–07, 245 lines) moved to
  `decisions_hydra2.md`, and the remaining entries got dated headings in chronological order.
- **Train schedules stay self-contained.** Having each of the five `conf/train` schedules inherit a
  shared `common.yaml` (Hydra `defaults: [common, _self_]`) was tried and reverted the same day: the
  developer prefers every schedule to be readable as one complete file, the same choice feature 07
  made for experiment files. The cost is ~25 repeated lines per schedule.
- **`shortrun` is the project default; `conf/train/default.yaml` is gone.** The old default (200
  steps, reduce-on-plateau, `eval_loss` selection, batch 16) was reached only by the two tutorial
  experiments and matched nothing anyone ran. The tutorial files (`sft_lora.yaml`,
  `sft_lora.sweep.yaml`) now fine-tune Qwen3.5-2B (was Qwen2.5-1.5B-Instruct, a model no other
  experiment uses) with the default schedule.
  *Reversed 2026-11-18:* `conf/train/default.yaml` is restored from history and `conf/config.yaml`
  points at it again; `shortrun` is selected with `override train: shortrun`.
- **`grid.py` refuses saved configs with retired keys** (`RETIRED_KEYS`, currently `prompt_format`)
  and prints the exact `sed` fix, instead of Hydra's struct error. Removing the line by hand was the
  documented procedure; the check is cheap and the message is the procedure.
  **Removed 2026-11-18:** no saved config from before the port is used any more, so such a file
  fails with Hydra's struct error again.
- **Smaller fixes.** `install/install_hf_custom.sh` now installs `hydra-core==1.3.7` (it never
  installed Hydra; `check_versions.py` reports it). `wandb.entity` is `Optional[str] = None` like
  every other optional key (it was `MISSING` with `null` in `config.yaml`). The stale
  `egs/synth_lrl/*/inf*.sh` recipes (the argparse CLI they called was removed in feature 09) are
  deleted. The zh-en `local_setting.sh.example` uses a placeholder path like fr-en's. Only
  `analysis/run_sacrebleu.py` is tracked under `analysis/`; the dated analysis folders and the W&B
  export script stay local. References to a non-existent `overview.md` are gone.
  Feature numbers in code comments are kept on purpose: they link code to `features/` directories.

---

## 2026-11-13: V100s run in emulated bf16, the same precision as every other card (15_running_on_v100)

**Decision:** `mt_model.load_base_model` asks `torch.cuda.is_bf16_supported(including_emulation=True)`
(was `False`). A V100 has no native bf16, but PyTorch emulates it, so V100 jobs now take the same path
as A100/L40S jobs: bf16 weights for `lora`, bf16 compute for `qlora`, bf16 mixed precision in the
Trainer. A100s and L40Ss are unchanged. Selecting a V100 needs no new code:
`slurm.gres=gpu:v100:1 slurm.constraint=32gb`. Measurements: `features/15_running_on_v100/data.md`.

- **Why.** Before, a V100 silently fell back to fp16, a different numerical setup from every result so
  far. fp16 gives empty output for Gemma 3 (overflow; the same trained model decodes correctly in bf16
  or fp32 on the same card). Emulated bf16 was the only precision that trained and decoded all three
  families (Qwen3.5, Gemma 3, Tiny Aya) correctly on a V100, within noise of the A100 controls, at the
  same memory. And with one precision everywhere, a run can resume, decode or merge on any card
  without changing numerics, so no hardware record, resume guard or merge guard was needed.
- **Alternatives rejected.** (1) fp16: breaks Gemma 3, and differs numerically from all existing
  results. (2) fp32: doubles weight memory, so larger models don't fit in 32 GB, and is much slower
  than fp16 where fp16 works. (3) A per-family rule (fp16 for families validated by a smoke test, fp32
  otherwise): fastest, but V100 runs would then differ numerically from A100 runs, which needs a
  validated-families list, a hardware record per run, resume and merge guards, and reporting. A
  `precision` config key was rejected for the same reason, and because it would put a card-specific
  setting into experiments that also run on A100s.
- **Cost.** Emulated bf16 was the slowest V100 option measured for every family; a V100 job takes
  several times as long as on an A100. Part of the measured gap may be the card model rather than the
  precision (`gpu:v100` covers a V100S-PCIE and a V100-SXM2-LS, and the runs were split between them).
  Accepted: V100s are extra capacity for when A100/L40S queues are the bottleneck, and a slow run that
  is directly comparable is worth more than a fast one that needs an asterisk.
- **Full-length replication (2026-11-15).** Tiny Aya fr-en LoRA, the slowest family in bf16, rerun
  unchanged on a V100: same best step (100) and early stop (250) as the A100 run, dev BLEU-lc +0.08,
  test BLEU-lc −0.37 (acceptance band 0.5), train runtime 7.8× the A100's.
- **Scope.** LoRA validated on all three families, QLoRA on Qwen3.5-2B (50-step smoke tests against A100
  controls). Full fine-tunes stay on A100s.
- **cuDNN module dropped from `install/path.sh`, same feature.** The cluster's `cudnn/9.1.1.17_cuda12`
  module shadowed the newer cuDNN bundled with the torch wheel, so any cuDNN call failed on every card.
  No earlier run hit it because none called cuDNN; the first was a fp16 Qwen3.5 training step on a V100.
  Assumed: the submitting shell loads no cuDNN module (`path.sh` stops loading it but does not unload it).
- **Found along the way.** The pinned Transformers ignores the requested dtype for Qwen3.5 and loads its
  stored bf16, so Qwen3.5 `full` fine-tunes have trained bf16 weights, not fp32 (Gemma 3 and Tiny Aya
  full runs are fp32). Not addressed here.

## 2026-11-19: Continued pre-training as its own launch kind, with SFT-only train keys forced (16_cpt)

**Decision:** `hfmt/cpt_monotext_bitext.py` continues pre-training on raw text (monotext and/or both
sides of the bitext, packed by TRL, no chat template) and is launched with `launch.sh cpt`. A CPT
experiment is its own yaml with a `- cpt: <option>` default; the optional `cpt` block marks a CPT run in
composed and saved configs, and `sft`/`cpt` launches refuse each other's configs. The training steps it
shares with SFT moved, unchanged, into `hfmt/train_common.py`. Examples: `egs/synlrl/`.

- **Separate CPT and SFT yamls, not one yaml for both.** A shared yaml (`cpt:` with its own `train:`, the
  launch kind picking one) needed the `cpt` block stripped from SFT run configs, guards against overrides
  that silently do nothing, a second nested `TrainConfig`, nested run folders with new naming, and still
  shared `peft`/`slurm`/`decode` between the stages. With separate yamls, `cpt` marks the run kind by
  itself, each stage has its own settings, and the SFT-after-CPT yaml records the link in its
  `checkpoint` (`.../cpt_lora/model_merged`).
- **No new required key.** `cpt` and `data.monotext` are optional, so every saved `run_config.yaml`
  still composes; a `dataset.yaml` can list `monotext` for both kinds (SFT ignores it, CPT ignores `test`).
- **`conf/train/` stays SFT-only; CPT forces five keys.** `CPT_FORCED_TRAIN` (packing, no
  completion-only loss, no dev decoding, eval_loss selection) replaces what the train option says, so any
  schedule works for CPT. Rejected: checking the keys (would refuse 6 of the 8 schedules, which decode or
  select on BLEU) and a `conf/train/cpt.yaml` (would put CPT knowledge in `conf/train/`). Applied by
  `grid.py` before saving, so `run_config.yaml` says what ran, and again by the script for direct runs.
- **CPT never decodes** (data may be large; efficiency matters): no MT callback, no test decoding. The
  model/ check compares a fresh dev eval_loss with the logged one (tolerance 5e-3 relative; the GPU smoke
  test measured 9e-4).
- **`monotext_ratio` mixes, it doesn't cut.** `interleave_datasets(..., "all_exhausted")`: every example
  of both sources is used, the smaller source repeated; `train.max_steps` sets how much is trained.
- **Packing per model family.** TRL's `bfd` packing is padding-free (position_ids restart per example).
  Measured (`features/16_cpt/test_packing_leak.py`, job 1252491): packed and one-at-a-time losses match for
  Tiny Aya global and Qwen3-0.6B, but Qwen3.5's Gated DeltaNet layers carry state across packed examples
  (up to 1.4 nats per example). Qwen3.5 isn't run with CPT here, so nothing changes; README suggests
  `cpt.packing_strategy=wrapped` for it.
- **Also:** `grid.py` refuses an absolute `checkpoint` path that doesn't exist (any flow);
  `tools/run_status.py` finds experiments with `- ../dataset`-style defaults and tells apart pair folders
  that share run_names by `output_root`.

## 2026-12-21: Dataset preprocessing: columns computed once, filters as row lists, export of one filter (17_dataset_preprocessing)

**Decision:** `dataset_preprocessing/` scores and filters bitext in its own top-level folder, launched by
its own `launch.sh` (`ingest`, `compute`, `filter`, `report`, `export`, `status`, `serve`). Recorded now
that every step has run on the full WMT25 Japanese-Chinese data (27.4M rows) and the filters chosen on
the report pages give the training sets. Design: `features/17_dataset_preprocessing/plan.md`.

- **Two passes.** A step computes its columns once per row (slow, an sbatch array over shards, resumed
  by the same command). A filter is conditions on columns and is run again at will. So a threshold
  changes without a GPU, and a model is never run twice on a row.
- **A row id is (file id, line) of the raw file**, and a filter's output is a list of row ids. Filters
  chain by naming another filter's row list as their input, and may use any step's columns
  (`<step>.<column>`). Text is never rewritten.
- **One conda environment per model step**, the CPU steps share one. COMET, LASER (fairseq from 2022)
  and sentence-transformers do not install together, and a problem in one must not block another.
  Every new environment is checked before a launch (import as a job does it, then the step's test with
  the real model on a GPU node): three faults on 2026-12-17 were found only that way.
- **Plain YAML, no Hydra, one step launched at a time by name.** The pipeline yaml lists files, steps
  and filters; there are no sweeps or groups to compose, and the developer reads a step's report
  before deciding the next. The runner is a small in-repo one that submits and returns, like
  `egs/launch.sh`.
- **Reports are pages served from all rows** (a local FastAPI server on the pulled work folder), built
  from the columns a step declares. A page with a sample inside it was built first and replaced: it
  could only estimate what several conditions keep.
- **Leaving datasets out is a step** (`dataset_selection`), not a condition in every filter, and
  `deduplicate` counts copies among the selected datasets, so it is computed again when the selection
  changes.
- **`export` writes one filter's row list as the two training files and has no settings.** The planned
  subset recipe (pool, sort, sample, seed) was not built: a different training set is another filter,
  so the pipeline yaml alone says which rows a training file holds. An export is refused while a
  filter before it is out of date.
- **Dropped:** the check of the quality models against published WMT24 annotations (thresholds were
  set on the pages with all six scores side by side), further work on requeued tasks, and the
  half-against-full precision comparison on real rows.

## 2026-12-29: Several pinned conda envs inside the checkout, chosen by an `env` key (18_multi_env)

**Decision:** the single conda env `hfmt` and the `transformers` submodule are replaced by several environments defined in
`install/envs/<name>/`, installed in `env/<name>/` of the checkout by `install/install_env.sh`, and chosen per run with the
config key `env`. Design: `features/18_multi_env/plan.md`; measurements: `data.md` there.

- **Several environments, because versions conflict.** A new Transformers has to be compared with the old one before it
  replaces it, and verl with vLLM needs another torch, CUDA and Python than training here does. A problem in one env
  doesn't touch the others.
- **Transformers from pip, not a submodule.** Nothing in the submodule was changed, and the old env loaded an editable
  install from another clone, so an edit there would have changed our runs without a trace in `git_rev`.
- **Complete locks, never repaired by hand.** `requirements.lock` names every package and is installed with `--no-deps`; the
  installer compares the result with it. Other versions are a new definition under a new name. In the checkout, so that each
  checkout has its own; the price is that it can't be moved.
- **`env` is saved in `run_config.yaml` and `job.sh` activates that one**, so a resume or merge uses the run's own
  environment even after the default changes. It isn't sweepable: one launch has one environment.
- **Default: `hfmt-core-tfmr-5.18`** (Transformers 5.18, trl 1.20, torch still 2.10). Against 5.8, on Qwen3.5, Gemma 3 and
  Tiny Aya: identical prompts and token ids, zero-shot BLEU within 0.25, short LoRA runs within 0.11 dev BLEU.
- **Two verl environments.** `hfmt-verl-0.10` is wheels only; `hfmt-verl-0.10-full` adds what must be
  compiled (flash-attn, NVIDIA's apex, transformer-engine) and Megatron, so a build problem can't block the first. The
  verl project's prebuilt wheels weren't used: its transformer-engine needs a newer glibc than the cluster has, and the
  others come without published hashes. deep-ep is left out (mixture-of-experts models only).

## 2026-12-30: RL with verl as a separate add-on (19_verl_setup)

**Decision:** RL has its own launcher (`rl_egs/`), config (`rl_conf/`) and code (`hfmt/rl_*.py`), runs in its own conda env, and
returns an ordinary checkpoint. Design: `features/19_verl_setup/plan.md`; measurements: `data.md` there.

- **Separate, not another kind of `egs/launch.sh`.** verl needs other versions, other GPU preparation (MPS) and other settings.
  This way it can change or be removed without touching SFT, CPT or inference.
- **Our config, translated in one function.** verl's config has hundreds of keys and changes between versions. A key it
  doesn't know stops the run, so an upgrade can't silently drop a setting. A free `verl:` block covers the rest.
- **A subclass of verl's trainer, not its checkpoint callback.** The best step is chosen by corpus BLEU, which verl doesn't
  compute, and the callback runs before the step it saves is evaluated. The subclass wraps a few methods and changes no training. It also stops
  the run when a sample fails, which verl only logs.
- **We open the W&B run, verl doesn't.** Its logger also uploads the run metadata and can upload prompts and translations.
- **The result is full weights, decoded by SFT's inference job.** Test scores come from the same decoding code as for SFT, so they compare.
  Since 2026-12-31 the command is `rl_egs/launch.sh inf <run>/rl_run_config.yaml`. Before, each run wrote a `decode.yaml` for
  `egs/launch.sh inf`, whose output landed in `base_ckpt_inf/` and looked like the untrained model's. `rl_grid.py` does the
  translation, so `grid.py` needs to know nothing about RL.
- **CometKiwi and language identification run as servers of their own**, because COMET can't be installed with verl. They reuse the
  environments of `dataset_preprocessing/`. Translations that copy the source or are in another language get reward 0: on
  mmtc fr-en, CometKiwi gives an untranslated source 0.73 on average and a reference 0.80.
- **Difficulty filter: two commands and shares.** `score` is a GPU job per checkpoint, `data filter=` takes seconds, so thresholds can be
  tried freely. They are shares of the scored sources and so mean the same for every reward. A filter is applied only when it is
  asked for, never because scores happen to exist.

## 2026-12-31: Seq2seq training as a kind of the SFT workflow, the family from the checkpoint (20_seq2seq)

**Decision:** Encoder-decoder MT (Marian as OpusMT publishes it, M2M100, NLLB) is trained by `hfmt/train_seq2seq.py`,
launched as `egs/launch.sh train_seq2seq`, in `egs/` and `conf/` beside SFT and CPT. It replaces the old command-line
`train_seq2seq.py` and its `egs/translation/` recipes. Design: `features/20_seq2seq/plan.md`; checks: `todo.md` there.

- **In the SFT branch, not a separate add-on like RL.** Seq2seq needs the same environment and the same steps after
  training (dev BLEU, resume, `model/`, test decoding, `inf`, `merge`, `run_status.py`). Only loading, languages,
  encoding and decoding differ, and they sit in `seq2seq_model.py`, which `mt_model` calls. Whisper and SeamlessM4T
  would be further families there.
- **One `seq2seq` block; the family is read from the checkpoint.** The block (`init`, `max_length`, `src_lang`,
  `tgt_lang`) marks the kind, as `cpt` does. There is no family key: it would have to agree with the checkpoint's
  `model_type`, which `grid.py` reads from `config.json` before launch to check the family's rules. A block per
  family was considered and dropped: most of its keys would be the same.
- **`instruction` became optional.** It has no meaning for these models. `check_config` requires it for SFT and CPT
  and refuses it for seq2seq, so a forgotten instruction still stops an SFT launch.
- **Kept lightweight.** The checkpoint's tokenizer and architecture are always used; no checks on peft combinations
  (qlora with random weights, for instance): those are the user's choice. Defaults are general, not tuned to the
  TED example.
- **transformers' `Trainer`, with a collator of ours.** With label smoothing the Trainer removes the labels from the
  batch, and M2M100/NLLB can't make decoder inputs without them (Marian can). `seq2seq_model.collator` adds them,
  shifted as the models' own code does.
