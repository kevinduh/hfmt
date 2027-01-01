# HFMT - Machine Translation and Cross-lingual NLP scripts based on HuggingFace Transformers

## Installation

```bash
git clone https://github.com/kevinduh/hfmt.git
cd hfmt/
bash install/install_env.sh hfmt-core-tfmr-5.18 2>&1 | tee hfmt-core-tfmr-5.18_install.log
```

This installs a conda environment with Hugging Face Transformers 5.18 and everything else the scripts
need into `env/hfmt-core-tfmr-5.18/` (git-ignored, about 8 GB). It is complete when the output ends with
"Installed versions: ...". On another system, first edit the conda path in `install/conda.sh` and the
cluster modules in `install/envs/<name>/modules.sh`.

Each folder of `install/envs/` defines one environment, with the exact version of every package in
`requirements.lock`. Install the ones you need, each with `install_env.sh <name>`:

| Environment | For | Size |
|---|---|---|
| `hfmt-core-tfmr-5.18` | everything `egs/launch.sh` runs (the default) | 8 GB |
| `hfmt-core-tfmr-5.8` | the same with Transformers 5.8: runs started in it, and the shell recipes in `egs/summarization/` | 8 GB |
| `hfmt-verl-0.10` | `rl_egs/launch.sh`: reinforcement learning with [verl](https://github.com/verl-project/verl) (FSDP backend) and vLLM; needs `attn_implementation=sdpa`; not for V100s | 11 GB |
| `hfmt-verl-0.10-full` | the same plus flash attention and verl's Megatron backend | 12 GB |

`hfmt-verl-0.10-full` compiles some packages for 20 to 40 minutes,
so install it on a CPU node: `srun -p cpu -c 40 --mem=150G --time=2:00:00 bash install/install_env.sh hfmt-verl-0.10-full`.
(`dataset_preprocessing/` has its own environments and installer.)

* **Which one a job uses** is the `env` key: the default is in `conf/config.yaml`, and an experiment yaml
  or the command line (`env=<name>`) can override it. It is saved with the run, so resuming and merging use the
  same environment. It can't be swept.
* **By hand**, from the repo root: `export HFMT_ENV=hfmt-core-tfmr-5.18; source install/path.sh`.
  `egs/launch.sh` activates the environment itself.
* **Never change an installed environment** (no `pip install` in it). For other versions, add a definition
  under a new name; to reinstall, remove `env/<name>/` first. Moving the checkout breaks its
  environments, so reinstall them after a move.

## Code Structure

* `hfmt/`: the Python entry points. `sft_translation.py` (supervised fine-tuning of decoder-only LLMs
  for MT: QLoRA, LoRA or full), `cpt_monotext_bitext.py` (continued pre-training on monotext and
  bitext), `inf_translation.py` (inference with a trained run or a downloaded checkpoint) and
  `merge_model.py` (merge a LoRA/QLoRA run into a full checkpoint) are configured with Hydra and
  launched with `egs/launch.sh` (next section), as is `train_seq2seq.py` (encoder-decoder MT: Marian,
  M2M100, NLLB; `seq2seq_model.py` holds what is specific to them). `train_common.py` holds the training
  steps SFT, CPT and seq2seq share. `decode_summarization.py` takes command-line arguments.
* `egs/`: recipes. `egs/mmtc/<src>-<trg>/` holds the Hydra SFT experiments; `egs/synlrl/<src>-eng/` has
  SFT and CPT examples; `egs/tedtalks/de-en/` the seq2seq examples.
  `egs/summarization/` holds plain shell scripts for the command-line entry point: they activate
  the conda environment named in their `HFMT_ENV` line (`hfmt-core-tfmr-5.8`, which has to be installed
  too) with `install/path.sh` and need
  `export HFMT_ROOT=path/to/this/repo` to find everything; `egs/launch.sh` finds the repo itself.
* `rl_egs/`, `rl_conf/`, `hfmt/rl_*.py`: reinforcement learning with verl, separate from the rest (last section).
* `conf/`: the SFT base config and its option groups. `tools/`: cluster helpers (GPU availability,
  run status, model inspection, checkpoint cleanup). `analysis/`: a standalone BLEU/chrF/TER scorer.

Training logs to [Weights & Biases](https://wandb.ai/), so set up a free account. Only config and
aggregate metrics are sent there, never data (see `CLAUDE.md`).

## Running SFT experiments (decoder-only MT, Hydra)

`hfmt/sft_translation.py` (training) and `hfmt/inf_translation.py` (inference) are configured
with [Hydra](https://hydra.cc). The schema in `hfmt/hydra_config.py` defines every key and its
type but holds no default values; defaults live in yaml only:

* `conf/config.yaml`: the defaults list and project-wide settings (`env`, `slurm`, `wandb`, `inf_name`).
* `conf/<group>/<option>.yaml`: swappable bundles, selected with `override <group>: <option>` in an
  experiment or `<group>=<option>` on the command line. Each file's header comment says what it is for.
  * `train/`: the schedules. `default` is the default; `shortrun`, `midrun`, `longrun`, `full_finetune_short`,
    `lora_anneal_short`, `lora_large_data` and `lora_frequent_decode` are the others; `seq2seq_scratch` and
    `seq2seq_finetune` are for seq2seq experiments.
  * `peft/`: the fine-tuning method. `qlora_default` (4-bit base + LoRA), `lora_default` (bf16 base +
    LoRA), `full_finetune`, and per-model all-linear LoRA options (`lora_qwen3_5_all_linear`,
    `lora_gemma3_all_linear`, `lora_tiny_aya_all_linear`).
  * `decode/`: generation settings (`default`).
  * `cpt/`: continued pre-training data and packing (`default`), added only by CPT experiments with a
    `- cpt: <option>` line (see "Continued pre-training").
  * `seq2seq/`: encoder-decoder training (`default`), added only by seq2seq experiments with a
    `- seq2seq: <option>` line (see "Seq2seq training").
* the experiment folder, e.g. `egs/mmtc/fr-en/`:
  * `dataset.yaml`: `data_root`, `src`, `trg` and the train/dev/test file lists. Several train or
    dev files are concatenated in order; several test files are each decoded and scored on their
    own (a `test.trg` entry may be `null` for a test set without reference, or `test.trg` may be
    left out). A dataset yaml may also list absolute paths instead.
  * `local_setting.sh` (untracked, one per machine): `export HFMT_DATA_ROOT=...`, where this
    machine keeps the data. Copy `local_setting.sh.example` to create it.
  * `sft_lora.yaml`: a **single-run** experiment (one job): LoRA on Qwen3.5-2B with the default
    schedule. It sets `run_name`, `checkpoint` and `instruction`, and picks options with
    `override <group>: <option>` lines.
  * `sft_lora.sweep.yaml`: a **sweep** experiment. Its grid in `hydra.sweeper.params` (here 2
    learning rates x 2 LoRA ranks = 4 jobs) always runs in full.
  * the other yamls in each pair's folder are full fine-tunes of Qwen3.5-4B, Gemma 3 4B and Tiny Aya;
    each header says what it runs.

**Prompt.** `instruction` is prefixed to each source sentence as the user turn and rendered with the
checkpoint's chat template; every render passes `enable_thinking=False` (`hfmt/mt_model.py`
`CHAT_TEMPLATE_KWARGS`), which turns off Qwen3.5-4B's default thinking and is ignored by templates
without it. SFT and CPT experiments must set `instruction`; seq2seq experiments must not.

### Training

Launch from a login node; jobs go to Slurm as one array, and the command returns right away:

```bash
export HFMT_ROOT=`pwd`
cp egs/mmtc/fr-en/local_setting.sh.example egs/mmtc/fr-en/local_setting.sh   # once; then edit the path
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml                       # 1 job
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.sweep.yaml                 # 4 jobs
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml peft.lora.r=16 train.max_steps=2000       # overrides
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml peft.lora.r=8,16      # a comma list makes a grid
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml peft=lora_default     # another fine-tuning method
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml slurm.gres=gpu:l40s:1 # Slurm resources: slurm.*
bash tools/run_on_free_gpu.sh sft egs/mmtc/fr-en/sft_lora.yaml            # pick the freest GPU type
LOCAL=1 bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml               # run here (e.g. on a GPU node)
DRYRUN=1 bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.sweep.yaml        # prepare, print sbatch, don't submit
```

Before submitting, every job's config is built and checked and saved, fully resolved, in the
job's **run folder**:

* one job: `egs/mmtc/fr-en/outputs/<run_name>/`
* grid: `egs/mmtc/fr-en/outputs/<run_name>-<idx>/`, with `<run_name>.grid.txt` listing each
  index's values. Change `run_name` when you change a grid's shape.

A run folder holds `run_config.yaml`, `git_rev`, the Slurm log, the training log,
`dev.step_*.pred`, `trainer_state.json` (the Trainer's final state: every evaluation's loss and
dev BLEU/chrF/TER in `log_history`, `best_metric`, `best_global_step`), `model/` (adapter or full
weights, the tokenizer, and `training_info.yaml`: the step whose weights it holds, the best
`metric_for_best_model` value and step, whether training stopped early, and the dev scores of the saved
weights — `dev.model.pred` — with `model_dev_check`, which compares them with that step's dev BLEU), and for the test sets
`test1.pred.trg`, `test2.pred.trg`, ... (in `data.test.src` order) with `scores.json`. Test
scores also go to the W&B run summary as `test/test<i>/sp_bleu` etc. The W&B run has the same name as the
folder and is grouped by `run_name`; only config and aggregate metrics are sent to W&B. Launching
into an existing folder prints a warning and reuses it (training restarts from scratch).

**Which GPU.** `slurm.gres` picks the card: `gpu:a100:1` (default), `gpu:l40s:1`, or
`gpu:v100:1 slurm.constraint=32gb` for the 32 GB V100s. `tools/run_on_free_gpu.sh` chooses between
A100 and L40S only, so a V100 is always an explicit choice. Every card trains and decodes in bf16: a
V100 has no native bf16 and PyTorch emulates it (`mt_model.load_base_model`), so V100 runs are
numerically comparable with A100 runs but several times slower (`decisions.md`, 2026-11-13). On a V100:

* raise `slurm.time` well above the 4 h default for 4B-class models; a time-out is not requeued, so
  resume it as below;
* memory use is the same as on an A100, against a 32 GB limit: keep the effective batch at 64 with
  `train.train_batch_size=<b> train.gradient_accumulation_steps=<64/b>` and leave LoRA settings and
  `decode.batch_size` alone;
* LoRA and QLoRA runs are validated (`features/15_running_on_v100/data.md`); full fine-tunes and the 9B/12B models belong on A100s;
* a V100 replica of an existing experiment needs its own `run_name` (e.g. `<name>_v100`), or it
  reuses the A100 run's folder.

**How the saved model is checked.** `model/` is meant to hold the best checkpoint
(`load_best_model_at_end`). For a full fine-tune, training loads it itself with
`mt_model.load_checkpoint_weights` (`from_pretrained`, then a strict `load_state_dict`), because the
Trainer's own reload matches saved weight names against module names and for Qwen3.5 loads nothing and
only warns. Training then decodes dev once more with the saved `model/` (`dev.model.pred`) and compares
its BLEU with the callback's BLEU at that step: within 1 BLEU is `model_dev_check: ok` in
`training_info.yaml`, otherwise `MISMATCH: ...` (logged, not fatal). `tools/run_status.py` reports
mismatches and known-bad library warnings found in the logs.

Full fine-tunes trained before 2026-11-05 (Qwen3.5 for sure; any run whose Slurm log has
"There were missing keys in the checkpoint model loaded" and no `model_dev_check`): `model/`, both
`scores.json` and `training_info.yaml`'s `model_global_step` are the *last* step, not the best
checkpoint — the Trainer's reload loaded nothing (see `decisions.md`). `checkpoint-<best_global_step>/`
is kept, so decode it instead (an experiment yaml with `checkpoint:` set to that folder,
`peft=full_finetune`).

**Requeue.** Every job `egs/launch.sh` submits has `--requeue --open-mode=append`, so Slurm puts a
task back in the queue by itself after a node failure or a preemption; nothing needs to be run by hand.
When the task starts again:

* a training task that already has a `checkpoint-N/` continues from the last one, in the same run
  folder and the same W&B run, exactly as a resume (below); one without a checkpoint starts from step 0;
* an inference or merge task simply runs again from the start;
* the task keeps its job id and its log: the new attempt is appended to the same `slurm-*.out`, after a
  line `job.sh: requeued (restart <n>); resuming from the last checkpoint`.

Slurm does **not** requeue a task that exits with an error, runs out of memory, hits its time limit or
is cancelled with `scancel`: resume those as below. To requeue a running or pending task yourself
(e.g. to move it off a bad node), use `scontrol requeue <job id>` (`<job id>_<idx>` for one task of a
sweep); it restarts in the same way. Don't delete a run's `checkpoint-*` folders while its job is still
in `squeue`: a requeued task without them trains again from step 0 (`tools/run_status.py
--delete-checkpoints` skips such runs).

**Resume** a job that was cancelled midway (time limit, OOM, node failure, `scancel`) from its
last `checkpoint-N/`, by passing its run folder's `run_config.yaml`:

```bash
bash egs/launch.sh sft egs/mmtc/fr-en/outputs/sft_lora_sweep-1/run_config.yaml
bash egs/launch.sh sft egs/mmtc/fr-en/outputs/sft_lora/run_config.yaml slurm.gres=gpu:h100:1   # e.g. after an OOM
```

**What carries over.** The run continues in the same folder with the same config, using TRL's
`resume_from_checkpoint`. It restores the weights, optimizer, LR schedule, step count and position
in the data. The W&B run continues too (same run ID).

**What may change: `slurm.*` overrides only.** Anything else is refused.

**When it's refused:**
- the run has no checkpoint yet (launch the experiment again);
- it already finished (`model/` exists; use `launch.sh inf`);
- its newest checkpoint is incomplete (no `trainer_state.json`; delete that folder and resume
  again).

If the code changed since the launch (`git_rev`), you get a warning.

**Not restored (TRL's defaults):**
- the early-stopping patience counter starts again at 0;
- TRL's `num_tokens` metric starts again from 0;
- steps after the last checkpoint are trained again (their W&B rows appear twice).

Check `squeue` first: never resume a job that is still running.

**To change a run, don't resume it.** Launch the experiment yaml again with overrides and a new
`run_name`, e.g. `bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml train.seed=1 run_name=sft_lora-seed1`.

**Checking many runs at once.** `tools/run_status.py` lists every run folder with its training and
test-inference state and prints the command that fixes each unfinished one. It only prints; you
review and run the commands. States:
- finished: trained, and `launch.sh inf` has scored the test sets; or queued/running (from `squeue`);
- trained, inference not run, failed or queued (it prints `launch.sh inf` when nothing is queued);
- interrupted (it prints the resume command above);
- failed before its first checkpoint (it prints an `sbatch egs/job.sh sft <run folder>` that reruns
  just that folder from its saved config; resume refuses these);
- a `checkpoint-N/` or `model/` cut off while saving (it says which folder to delete).

It also reads the experiment yamls (next to a `dataset.yaml`, in a folder you pass or the one holding the
`outputs/` you pass) and lists those with fewer run folders of their `run_name` (in `outputs/` or
`complete/`) than grid points: never launched ones with their `launch.sh sft` command, part-launched sweeps
with how many of their jobs exist.

Each row shows the test scores of training's own end-of-run decoding and of `launch.sh inf`, and
whether inference reproduced training (same scores, identical `test<i>.pred.trg`). For failed jobs it
also shows the error line and the node, and points out nodes where several jobs failed:

```bash
python tools/run_status.py egs/mmtc/fr-en/outputs                         # every run + fix commands
python tools/run_status.py egs/mmtc/fr-en/outputs --slurm exclude=<node>  # fix commands avoid that node
python tools/run_status.py egs/mmtc/fr-en/outputs --exclude-failed-nodes  # ... avoid every node a job failed on
python tools/run_status.py egs/mmtc/fr-en/outputs --relaunch --exclude-failed-nodes  # ... and relaunch the runs whose job failed (asks first)
python tools/run_status.py egs/mmtc                                       # all pairs, + experiments not launched
```

**Housekeeping.** Runs you are done with can be moved into `egs/mmtc/fr-en/outputs/complete/`;
`run_status.py` skips that folder unless you pass it itself. Checkpoints are the bulk of the disk use
(a 4B full fine-tune checkpoint is ~50 GB). `run_status.py` lists, with their sizes, the runs whose
`checkpoint-*` folders can go: test scores written (for a run without test sets, a complete `model/`) and
no training job in squeue (`model/` alone isn't enough: it is saved before the dev check and test
decoding). `python tools/run_status.py egs/mmtc/fr-en/outputs --delete-checkpoints` deletes them after you
confirm, so unfinished runs stay resumable; both include the runs moved into `complete/`.
Run it on a login node, where squeue is available. `trainer_state.json` and `model/training_info.yaml` keep
the per-evaluation scores and the best step.

To debug one configuration directly (output goes to `outputs/<date>/<time>/` unless you pass
`hydra.run.dir=...`; add `--cfg job` to only print the config):

```bash
source egs/mmtc/fr-en/local_setting.sh
python -m hfmt.sft_translation --config-dir egs/mmtc/fr-en --config-name sft_lora train.max_steps=20
```

Decoding the dev set for BLEU during training is slow. `train.inference_callback_interval=N`
does it every N evaluations (and at the last step) instead of every evaluation; `0` turns it off.
Early stopping still runs at every evaluation. With a BLEU-type `metric_for_best_model`, the
evaluations without decoding get a never-best placeholder so the Trainer's best-checkpoint selection
keeps working (the placeholder never reaches W&B or `trainer_state.json`).

The LoRA options set `peft.lora.r`, `alpha`, `dropout` and `target_modules`. `target_modules` is a
list of exact module names. Names differ between model families, so look them up for a new checkpoint:

```bash
python tools/inspect_model.py Qwen/Qwen3.5-2B                # a model id or a local folder
```

### Inference

Decode one model per call. With a trained run's `run_config.yaml`, its `model/` is decoded; the
saved config gives the base model, fine-tuning method, prompt and decode settings. With an
experiment yaml, the experiment's `checkpoint` is decoded as downloaded (zero-shot); its `peft`
option only sets the precision (`lora_default` = bf16, `qlora_default` = 4-bit, `full_finetune` = fp32).

```bash
bash egs/launch.sh inf egs/mmtc/fr-en/outputs/sft_lora/run_config.yaml  # decoding with trained model
bash egs/launch.sh inf egs/mmtc/fr-en/sft_lora.yaml                     # decoding with base model (checkpoint)

bash egs/launch.sh inf egs/mmtc/fr-en/outputs/sft_lora/run_config.yaml decode.num_beams=5 inf_name=beam5
bash egs/launch.sh inf egs/mmtc/fr-en/outputs/sft_lora/run_config.yaml \
    'data.test.src=[/path/a.fr,/path/b.fr]' 'data.test.trg=[/path/a.en,null]' inf_name=ab
for rc in egs/mmtc/fr-en/outputs/sft_lora_sweep-*/run_config.yaml; do bash egs/launch.sh inf $rc; sleep 3; done
```

Output goes to `<run folder>/inf/<inf_name>/` for a trained run, and to
`<output_root>/<run_name>/base_ckpt_inf/<inf_name>/` for a base model checkpoint (`inf_name`
defaults to `test`). It holds `inf_config.yaml`, one `test<i>.pred.trg` per test file, and
`scores.json` with each test set's paths and, when it has a reference, `sp_bleu` (sacrebleu, flores200
tokenization), `bleu_13a` (13a tokenization, lowercased, exp smoothing), `chrf` and `ter`. A
run folder's `run_config.yaml` is never changed, and nothing is sent to W&B. With the run's own test
sets, the outputs are identical to those written at the end of training (training unwraps
Accelerate's autocast wrapper before its test decoding, and a QLoRA base gets the same fp32
preparation in both). `LOCAL=1`, `DRYRUN=1` and `slurm.*` overrides work as for training.

Saved configs aren't backward compatible: a run saved before a new required key was added fails the
checks (pass the key on the command line), and one that carries a key the schema has since dropped fails
with Hydra's struct error.

### Merging and a second round of SFT

A LoRA run can be merged into a full checkpoint, e.g. to start another round of SFT from it:

```bash
bash egs/launch.sh merge egs/mmtc/fr-en/outputs/sft_lora/run_config.yaml   # -> sft_lora/model_merged/
```

`model_merged/` holds full bf16 weights, the tokenizer, and `merge_info.yaml` (source run, base
checkpoint, `git_rev`). Only `slurm.*` overrides apply. A QLoRA run is merged onto its 4-bit base
dequantized to bf16, i.e. the weights the adapter was trained against (a warning notes the 4-bit
rounding; merged and adapter outputs were within ~0.3 BLEU). Use the merged model as the `checkpoint`
of another experiment.

```bash
bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml run_name=sft_lora_r2 \
    checkpoint=$PWD/egs/mmtc/fr-en/outputs/sft_lora/model_merged
```

### Continued pre-training (CPT)

`hfmt/cpt_monotext_bitext.py` continues pre-training on raw text, without a chat template: plain
next-token loss on every token, packed into rows of `cpt.max_length` tokens. Its model is then the
`checkpoint` of an SFT experiment. A CPT experiment is an ordinary experiment yaml with a
`- cpt: <option>` line in its defaults, launched with `cpt` instead of `sft`:

```bash
bash egs/launch.sh cpt   egs/synlrl/tuk-eng/cpt_lora.yaml                       # -> outputs/cpt_lora/
bash egs/launch.sh merge egs/synlrl/tuk-eng/outputs/cpt_lora/run_config.yaml    # lora/qlora -> model_merged/
bash egs/launch.sh sft   egs/synlrl/tuk-eng/sft_lora_after_cpt.yaml             # checkpoint: .../model_merged
```

`launch.sh sft` refuses a CPT experiment and `launch.sh cpt` an SFT one, also for a resume
(`launch.sh cpt <run folder>/run_config.yaml`). A full fine-tune's `model/` is a checkpoint without merging.

* **Data.** It comes from the same dataset yaml as SFT. `data.monotext` (a list of files, one example per
  non-empty line) can sit in a shared `dataset.yaml`: SFT ignores it, and CPT ignores `data.test`.
  * `cpt.use_monotext`, `cpt.use_bitext`: which sources to train on (`data.monotext`, `data.train`).
  * `cpt.bitext_format`: `separate` (each side its own example) or `concat` (`src + " " + trg`).
  * `cpt.monotext_ratio`: with both sources, the probability that an example is drawn from monotext.
    It sets the mix, not how much is trained. Every example of both sources is used, the smaller source
    is repeated to keep the ratio, and `train.max_steps` decides how much is trained. It counts lines,
    not tokens; the log shows the token share per source.
  * Dev loss is on `data.dev`, formatted like the bitext.
* **Schedule.** Any `conf/train/` option works. CPT sets the train keys that only make sense for SFT,
  whatever the option says: `packing: true`, `completion_only_loss: false`, `inference_callback_interval: 0`,
  `metric_for_best_model: eval_loss`, `greater_is_better: false` (`hydra_config.CPT_FORCED_TRAIN`).
  `launch.sh cpt` prints each change and saves the forced values in `run_config.yaml`; overriding one of
  them on the command line is refused.
* **No decoding.** CPT never decodes: no dev BLEU, no test decoding, no `scores.json`. At the end,
  `model/training_info.yaml`'s `model_dev_check` compares a fresh dev `eval_loss` of `model/` with the one
  logged at its step. A zero-shot BLEU of a CPT model: `launch.sh inf <run folder>/run_config.yaml`.
* **Batch size.** `train.train_batch_size` counts packed rows of `cpt.max_length` tokens, far more
  tokens per step than an SFT batch of sentence pairs. Tiny Aya global with LoRA used 13 GiB at 2 × 1024
  tokens on an A100.
* **Packing and model families.** TRL's default `bfd` packing flattens a batch into one row whose
  `position_ids` restart at each example; TRL ends each example with the tokenizer's `eos_token` (Tiny
  Aya's is its end-of-turn token). Transformers keeps examples apart in attention layers: packed and
  one-at-a-time losses matched for Tiny Aya global and Qwen3-0.6B. Qwen3.5's linear-attention (Gated
  DeltaNet) layers get no example boundaries and carry state from one packed example into the next
  (measured: up to 1.4 nats per example; `features/16_cpt/test_packing_leak.py`). For Qwen3.5 and other hybrid linear-attention models, use
  `cpt.packing_strategy=wrapped`: plain concatenate-and-chunk, so every layer sees across examples alike.

### Seq2seq training (Marian, M2M100, NLLB)

`hfmt/train_seq2seq.py` trains an encoder-decoder MT model: Marian (as OpusMT publishes it, e.g.
`Helsinki-NLP/opus-mt-de-en`), M2M100 (`facebook/m2m100_418M`) or NLLB (`facebook/nllb-200-distilled-600M`).
The model keeps its checkpoint's tokenizer and architecture, and starts from the checkpoint's weights or from
random ones. A seq2seq experiment is an ordinary experiment yaml with a `- seq2seq: <option>` line in its
defaults, before the `override` lines, launched with `train_seq2seq`:

```bash
bash egs/launch.sh inf           egs/tedtalks/de-en/seq2seq_nllb_finetune.yaml      # zero-shot -> base_ckpt_inf/
bash egs/launch.sh train_seq2seq egs/tedtalks/de-en/seq2seq_nllb_finetune.yaml      # -> outputs/seq2seq_nllb_finetune/
bash egs/launch.sh train_seq2seq egs/tedtalks/de-en/seq2seq_opus_mt_scratch.yaml slurm.time=24:00:00
```

Everything after training is as for SFT: dev BLEU and early stopping, resume
(`launch.sh train_seq2seq <run folder>/run_config.yaml`), `model/` with `training_info.yaml`, test decoding,
`launch.sh inf`, `launch.sh merge` for lora runs, and `tools/run_status.py`. `launch.sh sft` and `cpt` refuse a
seq2seq experiment, and `launch.sh train_seq2seq` refuses theirs.

* **The `seq2seq` block** (`conf/seq2seq/default.yaml`):
  * `init`: `pretrained` (the checkpoint's weights) or `scratch` (random weights from its config, seeded with
    `train.seed`). `launch.sh inf` refuses an experiment with `init: scratch`: there is nothing to decode yet.
  * `max_length`: source and target tokens kept per pair; the log counts the pairs it cuts. At most the
    checkpoint's positions (Marian 512, M2M100 and NLLB 1024).
  * `src_lang`, `tgt_lang`: the language codes, if the family needs them.
* **The family comes from the checkpoint** (`model_type` in its `config.json`, read by `launch.sh` before
  anything is submitted). There is no key for it:

  | Family | `model_type` | `src_lang` / `tgt_lang` | e.g. German to English |
  |---|---|---|---|
  | Marian (OpusMT) | `marian` | `src_lang` unset; `tgt_lang` only for a multilingual checkpoint, sent as a `>>tgt<<` prefix | unset / unset |
  | M2M100 | `m2m_100` | both required | `de` / `en` |
  | NLLB | `m2m_100` (NLLB tokenizer) | both required, FLORES-200 codes | `deu_Latn` / `eng_Latn` |

  A code the tokenizer doesn't know stops the job at its start. The target code is put first in each
  reference and forced as the first generated token.
* **No instruction.** `instruction` stays unset, and the source is encoded as the tokenizer does it.
* **Schedule.** `train: seq2seq_scratch` or `seq2seq_finetune` (any `conf/train/` option works). Two SFT-only
  keys are forced off whatever the option says (`completion_only_loss`, `packing`; `hydra_config.SEQ2SEQ_FORCED_TRAIN`).
* **peft.** `full_finetune` as for SFT. `lora_default` works on all three families (its `q_proj`/`v_proj`
  names exist in them). Nothing checks other combinations, such as qlora with `init: scratch`.
* **Licenses.** Check each checkpoint's model card before use; NLLB-200's is non-commercial.

## Reinforcement learning (RL) with verl

An add-on with its own launcher (`rl_egs/launch.sh`), config (`rl_conf/`) and conda environment (`hfmt-verl-0.10`); nothing
above depends on it. It trains with GRPO: the model translates each source several times, and translations that score above
the average of their source become more likely. One GPU is enough for a 2B model.

```bash
bash install/install_env.sh hfmt-verl-0.10                                  # once
cp rl_egs/mmtc/fr-en/local_setting.sh.example rl_egs/mmtc/fr-en/local_setting.sh    # once; set HFMT_DATA_ROOT
bash rl_egs/launch.sh data  rl_egs/mmtc/fr-en/rl_grpo.yaml                  # once per dataset: text -> parquet
bash rl_egs/launch.sh train rl_egs/mmtc/fr-en/rl_grpo.yaml [overrides]
bash rl_egs/launch.sh inf  rl_egs/mmtc/fr-en/outputs/rl_grpo/rl_run_config.yaml   # decode the test sets with the result
```

**The experiment yaml** sets `run_name`, `checkpoint` (a downloaded model, or an absolute path to a merged SFT run's
`model_merged/` or a full run's `model/`), `instruction` (the one the checkpoint was trained with), `train_parquet` and
`dev_parquet`. The components are the folders of `rl_conf/`: `algo`, `reward`, `train` and `lora` (`lora=none` trains all
weights). Comma lists make a grid, as for SFT. Settings of verl that have no key of ours go in the experiment's `verl:` block,
with verl's own names; they are applied last.

**Algorithms** (`algo=<option>`):

* `grpo` (default). Start here.
* `drgrpo` (Dr. GRPO): GRPO blows up small differences: a source whose translations score 0.70 and 0.71 counts as much as one with
  0.2 and 0.9. Dr. GRPO doesn't, so noise in the reward matters less. Try it with CometKiwi, whose differences are small.
* `dapo`: replaces sources whose translations all get the same reward, from which nothing can be learned. Before training there are few of
  them; they become many once the model has settled on one translation per source, so it is for longer runs. Such steps take a little longer.
  `algo.max_replaced` (4) limits the replacing to 4 times `train.sources_per_step` per step; the log says when it is reached.
* `rloo`: compares each translation with the mean of the source's *other* translations and, like Dr. GRPO, doesn't blow up small differences.
  Its loss is Dr. GRPO's times a number, so expect nearly the same training: choose one of the two, not both.
* `gspo`: as `grpo`, but each translation counts the same whatever its length (in the others, each token does), and the clip range limits the
  average change of a whole translation, not of each token. Made for long outputs and mixture-of-experts models. Averages move less than
  single tokens, so the default 0.2 is never reached in our tests (GRPO's hardly ever); `algo.clip_ratio=3e-4 algo.clip_ratio_high=4e-4`, reported
  for the GSPO paper, clips about a third of the tokens.

**Rewards** (`reward=<option>`, `hfmt/rl_rewards.py`). Every sampled translation gets one number, a weighted sum of terms:

```
reward = w1 * term1 + w2 * term2 + ...        the weights are reward.terms
reward = 0                                    if a check fails (below)
```

| Option | Reward | Needs a reference | Copy check |
|---|---|---|---|
| `bleu` (default) | `sentence_bleu` | yes | off |
| `chrf` | `chrf` | yes | off |
| `cometkiwi` | `cometkiwi` | no | on (0.8) |
| `bleu_cometkiwi` | `0.35 * sentence_bleu + 0.65 * cometkiwi`; without a reference `cometkiwi` | no, but used where there is one | on (0.8) |

The language check is off in all of them until the experiment sets `reward.target_language`. `rl_grpo_cometkiwi.yaml` in `rl_egs/mmtc/fr-en/`
is an example; despite its name it uses `bleu_cometkiwi`.

*The terms.* Higher is better, and each is about 0 to 1:

| Term | What it is | Compares the translation with |
|---|---|---|
| `sentence_bleu` | sacrebleu's smoothed sentence BLEU / 100, `flores200` tokenization (as our `sp_bleu`) | the reference |
| `chrf` | sacrebleu's sentence chrF / 100 | the reference |
| `length_ratio` | shorter length / longer length, in characters; in no option, add it against run-on output | the reference |
| `cometkiwi` | the score of `reward.comet_model` (`wmt22-cometkiwi-da`), a model trained on human ratings; 0 for an empty translation | the source only |
| `/path/to/file.py:function` | your own `function(source, translation, reference)`; needs a reference unless the file sets `function.needs_reference = False` | |

*Weights.* `bleu_cometkiwi` has 0.35 and 0.65 because BLEU varies about twice as much as CometKiwi among the translations of one source, so
both have about the same influence. Terms listed in an experiment yaml are **added** to those of the option; set a term of the option
to 0 to take it out. The command line can only change the weights of terms that are already there. A term with weight 0 is computed and
logged, and doesn't count. For example, chrF instead of BLEU, and a little length ratio:

```yaml
reward:
  terms: {sentence_bleu: 0, chrf: 0.8, length_ratio: 0.2}     # with `override reward: bleu`
```

*Rows without a reference.* The terms that need one are left out, and the rest is scaled up to the same total weight:
`reward = (sum of the usable w * term) * (sum of all w) / (sum of the usable w)`. A row must have a usable term with a weight above 0, or the launch is
refused; `require_reference: true` leaves such rows out instead.

*Checks.* A model can learn to please CometKiwi without translating. A failed check makes the reward 0 (a reward that is already negative stays):

* `reward.max_source_copy=0.8` (`null` = off): the translation's chrF against the *source* is above 0.8, so it repeats the source. Not
  counted if the reference's chrF against the source is above 0.8 too. This is the only use of the reference with `cometkiwi`.
* `reward.target_language=eng_Latn` (a GlotLID label; `null` = off): GlotLID finds another language, with a probability of at least 0.5.

Translations under 20 characters pass both checks, as names and numbers are often the same in both languages; a source under 20 characters
also passes the copy check.

*Example:* a translation with sentence BLEU 0.40 and CometKiwi 0.80.

| Setting | Reward |
|---|---|
| `reward=bleu` | 0.40 |
| `reward=cometkiwi` | 0.80 |
| `reward=bleu_cometkiwi` | 0.35 * 0.40 + 0.65 * 0.80 = 0.66 |
| the same, row without a reference | (0.65 * 0.80) * 1.00 / 0.65 = 0.80 |
| the same, with `reward.terms.sentence_bleu=0.5 reward.terms.cometkiwi=0.5` | 0.60 |
| `reward=bleu_cometkiwi`, a check fails | 0 |

*What the algorithm makes of it.* Only differences among the `n` translations of one source count: GRPO, DAPO and GSPO use
`(reward - mean) / standard deviation` within the source, Dr. GRPO `reward - mean`, RLOO `reward - mean of the others`. So a source that is hard for all its translations isn't
a disadvantage, and the total of the weights matters only with Dr. GRPO and RLOO.

*Installing.* `cometkiwi` runs in an environment of its own on the same GPU: `bash dataset_preprocessing/install.sh comet_quality`. The language
check needs `bash dataset_preprocessing/install.sh cpu` and
`hf download cis-lmu/glotlid model_v4.bin --revision 239893c93463dda1119e118891efe60ccf0062bf`.

*What to watch* in `dev_scores.jsonl`: `reward`, `reward_<term>`, `share_copied`, `share_wrong_language` and, where there are references, BLEU.
The best step is chosen by dev BLEU also when BLEU isn't in the reward (`train.metric_for_best_model`; dev data without references needs `reward` or `cometkiwi`).

**Difficulty filter (optional).** GRPO learns only from sources whose translations differ in quality. To train on those:

```bash
bash rl_egs/launch.sh score <experiment yaml>                  # GPU job -> dataset.scores.<run_name>.parquet (numbers only)
bash rl_egs/launch.sh data  <experiment yaml> filter=medium    # seconds -> dataset.medium.parquet
```

then set `train_parquet: dataset.medium.parquet`. `score` samples `score.samples` (8) translations of `score.max_sources` (100,000)
random sources with the experiment's checkpoint and reward; `null` scores all. Launching it again continues a job that stopped.
`filter=medium` keeps the half with the largest spread, without its hardest and easiest 10 %: 40 % of the scored sources.
`filter=strict` starts from the top 20 % and keeps 16 %: better if you have enough sources (100,000 scored give 16,000; a run of 200
steps uses 12,800).
Other shares: `filter.keep_spread=0.3 filter_name=narrow`, or a new file in `rl_conf/filter/`. They need no new scoring, nor do
other reward weights. The scores belong to one checkpoint and instruction (`score.name` tells several apart); training warns if
its own differ from the filtered file's. Clean raw bitext first (`dataset_preprocessing/`): misaligned pairs can have a large
spread too.

**The run folder** (`<experiment folder>/outputs/<run_name>[-<idx>]/`):

| File | What it is |
|---|---|
| `model/` | full weights of the best step (LoRA merged), a checkpoint for inference, SFT or another RL run; `training_info.yaml` says which step and how it scored |
| `inf/<inf_name>/` | test translations and `scores.json`, once `launch.sh inf` has run (below) |
| `dev_scores.jsonl` | dev BLEU, chrF, TER and rewards per evaluated step; step 0 is the starting checkpoint |
| `dev/<step>.jsonl` | the dev translations, with source and reference |
| `server_<name>.log` | logs of the CometKiwi and language servers: counts and times, no text |
| `metrics-<k>.jsonl` | verl's training metrics, one file per attempt |
| `checkpoints/` | the best and the latest step, removed once `model/` is complete |

The best step is the one with the highest dev `train.metric_for_best_model` (`bleu`, `chrf`, `cometkiwi` or `reward`). The starting checkpoint
isn't a candidate; the log warns if no step beats it.

**Inference.** `bash rl_egs/launch.sh inf <run folder>/rl_run_config.yaml [overrides]` decodes the test sets with the run's `model/` into
`<run folder>/inf/<inf_name>/`. It is the same job as an SFT run's inference, so the scores compare, and it takes the same overrides (see
"Inference" above), e.g. `decode.num_beams=5 inf_name=beam5` or other test files. To score the model before RL, decode the starting checkpoint
with `egs/launch.sh inf`. Runs from before 2026-12-31 also hold a `decode.yaml`: `egs/launch.sh inf` on it decodes the same trained
`model/`, but into a folder named `base_ckpt_inf/`.

**Resume.** A job that Slurm requeues continues from its latest checkpoint. After a cancellation or a time limit, launch the
saved config: `bash rl_egs/launch.sh train <run folder>/rl_run_config.yaml` (only `slurm.*` may change).

**If it goes wrong.** Out of GPU memory while training: lower `train.max_tokens_per_pass`; in vLLM: change
`rollout.gpu_memory_utilization`. If the reward falls to 0 within the first steps, lower `train.learning_rate`. The log says how many
prompts were left out for being longer than `rollout.max_prompt_length`.
