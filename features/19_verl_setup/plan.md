# 19_verl_setup: plan (v5, final)

Status: **complete** (2026-12-31). Groups A to G and I are built and in use; H (PPO) is deferred. Progress in `todo.md`, measurements in `data.md`.

"Read" means found by reading the installed verl 0.10.0 (`env/hfmt-verl-0.10/`). "Suspected" means a run has to show it.

## Decisions so far (developer, 2026-12-30)

- RL experiments live in a new `rl_egs/`, parallel to `egs/`, with their own `rl_egs/launch.sh`.
- Parquet files are made by a separate preprocessing step and shared by many RL jobs, not made by each job.
- `dataset.yaml` belongs to one dataset, so it sits in the pair folder (`rl_egs/mmtc/fr-en/`), as in `egs/`. The parquet files
  are written next to it as `dataset.<filter option>.parquet`.
- The instruction is set in the experiment yaml (`rl_grpo.yaml`), as in `egs/`. Scoring and filtering read the experiment yaml
  too, for its checkpoint, instruction and reward.
- The two-part difficulty filter (§3) is fine.
- One GPU is the normal case.
- RL trains on other data than SFT. mmtc fr-en is only a trial, so its size doesn't matter.
- Rewards: both BLEU and CometKiwi matter. CometKiwi runs as a small scoring server, with
  `wmt22-cometkiwi-da` for now.
- RL data may or may not have reference translations; the code handles both, also within one file (§3, §4).
- No QLoRA. PPO is deferred (2026-12-30, see "Group H" under Out of scope).
- No work on specific models for now; one automatic safeguard is proposed (F2).

## What we know already

**The developer's earlier run** (`/exp/kduh/p/mt/rl4mt`, `NOTES.verl.md`, 2026-11-25): Qwen3-0.6B, GRPO on gsm8k, one H200,
verl 0.10.0.dev, vLLM 0.29, flash attention.
- Without MPS it failed: "CUDA-capable device(s) is/are busy or unavailable". With MPS, all 580 steps finished in 6.4 hours.
- `ROCR_VISIBLE_DEVICES` had to be unset.
- Dev accuracy rose to 0.80, fell to 0.58 around step 340, and ended at 0.83. So the last step isn't reliably the best one.
- W&B had an `output.log`: verl's console output is captured unless we turn that off.
- One checkpoint of this 0.6B model took 7.3 GB.

**Not covered by that run:** released verl 0.10.0 with vLLM 0.34 and `sdpa`, `sbatch`, A100/L40S/H100, LoRA, a third process
(COMET) on the GPU.

**From verl's code:**

| # | Finding (read) | Consequence |
|---|---|---|
| F1 | Trainer and vLLM are separate processes on one GPU | MPS in the job script (§5) |
| F2 | verl trains on several sequences packed into one row. Attention layers can keep them apart; recurrent ("linear attention") layers carry state across unless told where each one ends. verl does that for `qwen3_5`, but our merged checkpoints are `qwen3_5_text`. Effect suspected, not measured | If a checkpoint's config lists `linear_attention` layers, set `use_remove_padding=false` (pad instead of pack). A few lines, no work per model |
| F3 | A LoRA adapter is cast to the base model's dtype | Keep the base in fp32; in bf16, small updates are rounded away |
| F4 | `save_contents: [hf_model]` writes full weights with the LoRA merged in | `model/` needs no merge step |
| F5 | No choice of a best checkpoint | We add it (§6) |
| F6 | The PPO critic is loaded with `attn_implementation="flash_attention_2"` written into the code (`verl/utils/model.py:475`); our `sdpa` setting doesn't reach it | PPO needs flash-attn, which only `hfmt-verl-0.10-full` has |
| F7 | `ray.init()` joins a Ray cluster it finds in `/tmp/ray` | Two of our jobs on one node could join each other; each gets its own (§5) |
| F8 | On resume, verl's file logger overwrites its metrics file | One metrics file per attempt |
| F9 | `rollout.trace.backend` can send prompts and outputs to outside services | Refused by our check, like `log_val_generations` |

## Design

### 1. Files

```
rl_egs/
├── launch.sh                    # launch.sh <data|score|train> <yaml> [overrides]
├── job.sh                       # one job: environment, MPS, Ray settings, COMET server, then Python
└── mmtc/fr-en/
    ├── dataset.yaml             # raw text for RL: same format as egs/mmtc/fr-en/dataset.yaml
    ├── dataset.base.parquet     # all training rows           (*.parquet and their .info.yaml: gitignored)
    ├── dataset.<filter>.parquet # the rows a filter keeps
    ├── dataset.dev.parquet      # dev rows, never filtered
    ├── rl_grpo.yaml             # one experiment
    └── outputs/<run_name>/      # run folders (gitignored)
rl_conf/                         # config.yaml + groups algo/ reward/ train/ lora/ filter/
hfmt/rl_translation.py           # our config -> verl's config, trains, picks the best step, writes model/
hfmt/rl_config.py                # schema, types only
hfmt/rl_grid.py                  # login-node checks and folders; reuses grid.py's helpers
hfmt/rl_data.py                  # bitext -> parquet, scoring, filter; the dataset class that builds prompts for verl
hfmt/rl_rewards.py               # reward functions
hfmt/rl_comet_server.py          # CometKiwi scoring server (runs in its own environment)
```

Existing files that change: `.gitignore` (its `egs/**` lines don't cover `rl_egs/`) and the docs. Nothing in `hfmt/`,
`conf/` or `egs/` changes, and no core file imports an `rl_*` module. Tests check that `test_grid.py` passes unchanged.

### 2. Usage

```bash
bash egs/launch.sh    merge  <SFT run>/run_config.yaml              # existing; LoRA/QLoRA SFT runs only
bash rl_egs/launch.sh data   rl_egs/mmtc/fr-en/rl_grpo.yaml         # once per dataset: raw text -> parquet
bash rl_egs/launch.sh score  rl_egs/mmtc/fr-en/rl_grpo.yaml         # optional, GPU: difficulty for its checkpoint
bash rl_egs/launch.sh data rl_egs/mmtc/fr-en/rl_grpo.yaml filter=<option>   # optional -> dataset.<option>.parquet
bash rl_egs/launch.sh train  rl_egs/mmtc/fr-en/rl_grpo.yaml         # many: runs on those files
bash rl_egs/launch.sh inf    <RL run>/rl_run_config.yaml            # decodes the RL model as SFT decodes
```

```yaml
# rl_grpo.yaml: this experiment is for running GRPO with a BLEU + CometKiwi reward on mmtc fr-en.
defaults: [config, dataset, override algo: grpo, override reward: bleu_cometkiwi, _self_]
run_name: rl_grpo_bleu_cometkiwi
checkpoint: <SFT run>/model_merged        # or model/ of a full run, or a hub id
instruction: "Translate French to English"
train_parquet: dataset.base.parquet       # or a filtered one
dev_parquet: dataset.dev.parquet          # never trained on: chooses the best step
```

`inf` turns the run's config into an ordinary inference config and starts `egs/job.sh inf` (until 2026-12-31 the run wrote a
`decode.yaml` for `egs/launch.sh inf` instead). Test scores then come from the same code and environment as every SFT score. `model/` can also be the `checkpoint:` of another SFT round.

### 3. Parquet files

All are written next to the `dataset.yaml` they come from, and named after it:

| File | Written by | Holds |
|---|---|---|
| `dataset.base.parquet` | `launch.sh data` | all training rows |
| `dataset.dev.parquet` | `launch.sh data` | dev rows, never filtered, so dev scores stay comparable |
| `dataset.scores.<name>.parquet` | `launch.sh score` | the sampled translations' rewards per source, for one checkpoint |
| `dataset.<filter>.parquet` | `launch.sh data filter=<filter>` | the training rows that `rl_conf/filter/<filter>.yaml` keeps |

Each has a small `.info.yaml` beside it (same name) that says how it was made: input files, row count, checksum and, for
scores and filters, the checkpoint, instruction, reward and thresholds. `base`, `dev` and `scores` can't be used as filter names.

- **A row:** the source, the reference (may be empty), the line number. No prompt, so one file works for every instruction,
  checkpoint and reward.
- **Prompts are built when verl loads the file**, by a small dataset class of ours (verl's `data.custom_cls`) that calls
  `mt_model.format_input_prompt` with the experiment's `instruction`: the same code as SFT. The chat template is applied after
  that, with the checkpoint's own tokenizer.
- **References are optional, row by row.** In `dataset.yaml`, a `null` in a `trg` list means that `src` file has no references
  (as `data.test.trg` already allows), and an empty line in a `trg` file means that row has none. `launch.sh data` prints how
  many rows have one. §4 says what the rewards do without it.
- **A file is not overwritten** once written; delete it to make it again. Runs record its name and checksum.

**Difficulty filter:** see "Group F in detail" at the end.

### 4. Algorithms, options and rewards

| `algo` | verl settings |
|---|---|
| `grpo` | `adv_estimator=grpo`, n samples per source, no critic |
| `drgrpo` | `grpo` + `norm_adv_by_std_in_grpo=false`, `loss_agg_mode=seq-mean-token-sum-norm`, fixed `loss_scale_factor` |
| `dapo` | `grpo` + separate lower/upper clip, group filtering with our limit (`algo.max_replaced`; verl's V1 trainer has none). No length penalty: translations are short, and the term `length_ratio` exists |
| `rloo` (added later) | `adv_estimator=rloo`; the usual clipped loss and `token-mean`, so it equals `drgrpo` up to a factor per update |
| `gspo` (added later) | `grpo` + `policy_loss.loss_mode=gspo`, `loss_agg_mode=seq-mean-token-mean` |
| `ppo` (deferred) | `adv_estimator=gae` + critic; needs `hfmt-verl-0.10-full` |

**Typed keys:** steps, learning rate, schedule, seed, sources per batch, n, mini-batch size, clip range, KL and entropy
coefficients, temperature, top-p, `max_new_tokens`, LoRA settings, vLLM memory share, eval and save frequency. Everything
else goes through one free-form block, `verl:`, merged last. A check refuses the keys that could send data out.

**Rewards** are functions `(source, hypothesis, reference) -> number`, combined as a weighted sum:

```yaml
terms: {sentence_bleu: 0.5, cometkiwi: 0.5}      # names in rl_rewards.py, or path/to/file.py:function
```

- Provided: `sentence_bleu` (flores200 tokenization, smoothed), `chrf`, `cometkiwi`, `length_ratio`.
- **Rows without a reference:** each term declares whether it needs one (`sentence_bleu`, `chrf` and `length_ratio` do,
  `cometkiwi` doesn't). Terms that need one are left out for such a row and the other weights are scaled up to the same total.
  GRPO compares only samples of the same source, which all use the same terms, so mixed files are fine.
- If a row has no usable term (e.g. a BLEU-only reward), the launch stops and says how many rows that concerns.
  `require_reference: true` trains on the rows with a reference instead.
- Each term is logged separately, as an average over the rows it applies to. Reward functions return numbers only, never text.
- BLEU and CometKiwi have different ranges and spreads, so equal weights don't mean equal influence. The scoring step prints
  each term's spread, to choose weights from.

**CometKiwi server.** See "Group E in detail" at the end.

### 5. Environment and GPU setup

`env: hfmt-verl-0.10` is the default in `rl_conf/config.yaml` and is saved with the run. `job.sh`, before Python starts:

- `unset ROCR_VISIBLE_DEVICES`.
- Starts MPS as in the request, stops it when the job ends, and checks that two processes can use the GPU at the same time.
  If not, the job fails right away with a clear message.
- `RAY_ADDRESS=local`, Ray's files under `$TMPDIR`, a fixed CPU count for Ray.

Slurm defaults: one A100, 8 CPUs, 64 GB (first guesses, to be measured). V100s are refused.

### 6. Checkpoints, best step, resume

- Dev is decoded greedily every `eval_steps`; we compute corpus scores from the outputs with `mt_model.score`, as in SFT.
- The step with the best dev score becomes `model/`, with `training_info.yaml` as in SFT. The metric is configurable: BLEU,
  chrF, CometKiwi or the mean reward. BLEU and chrF are computed on the dev rows with a reference; if there are none, choosing
  them as the metric is refused before launch.
- Only the best and the latest checkpoint are kept. `/expscratch/kduh` is 89% full.
- A requeued job, or launching the run's saved config again, continues from the last complete checkpoint.

### 7. Confidentiality

`logger=[console, file]`, plus `wandb` when enabled; `log_val_generations=0`; tracing refused; `WANDB_CONSOLE=off`. Before the
first real run, a test with made-up text and `WANDB_MODE=offline` searches the W&B folder for that text. Parquet files
and decoded dev outputs hold dataset text and are gitignored.

## Risks

| # | Risk | What we do |
|---|---|---|
| R1 | MPS worked on one H200 with an older verl; it may not with our versions, other cards, or COMET as a third process | Smoke test (A), again with COMET (E). Way out for COMET: a second GPU, or CPU |
| R2 | The model exploits the reward, e.g. copying the source or the wrong language for CometKiwi | Log each term separately; watch dev BLEU and chrF even when CometKiwi is the reward |
| R3 | CometKiwi slows every step | Measure in E; batch size and 16-bit weights are the first settings to try |
| R4 | RL gives no gain over SFT | Always compare with the starting checkpoint, decoded the same way |
| R5 | verl's key names change between versions | The mapping lives in one function, tested against the installed version |
| R6 | Exported weights don't load back for some model families | Round-trip test when a family is first used |

## Work order

- **A. Smoke test:** the earlier Qwen3-0.6B run for a few steps, in `hfmt-verl-0.10` with `sbatch` on an A100, with made-up
  sentences; includes the W&B check of §7.
- **B. Config and launcher:** `rl_conf/`, schema, `rl_grid.py`, `launch.sh`, `job.sh`, isolation tests.
- **C. Parquet files and rewards:** `launch.sh data`; BLEU, chrF, length; prompts compared with SFT's token by token.
- **D. GRPO end to end:** train, best step, `model/`, inference, resume; a trial on mmtc fr-en.
- **E. CometKiwi:** environment, server, combined reward.
- **F. Difficulty scoring and filter.**
- **G. Dr. GRPO and DAPO.**
- **H. PPO.** Deferred.
- **I. RLOO and GSPO** (asked for on 2026-12-30, after G).

README, `CLAUDE.md` and `decisions.md` are updated with D and with each later group.

## Out of scope

Megatron, several nodes, vision input, reward models trained by us, RL support in `run_status.py`.

**Group H (PPO), deferred by the developer on 2026-12-30.** `request.md` lists it, but:

- A critic helps mostly where several samples per source are costly. We draw 8, and GRPO's baseline is their mean.
- The critic is a second model on the same GPU, with its own learning rate and warm-up; GRPO's trainer already reserves 34 of an A100's 40 GB.
- verl loads the critic as a token-classification model. Transformers has such a class for `qwen3_5`, but not for `qwen3_5_text`, the type
  of our merged checkpoints.

To take it up again: `hfmt-verl-0.10-full` is installed and has the flash attention that the critic needs (F6). Untested idea: the
downloaded Qwen3.5 model (if it loads as `qwen3_5`) as the critic of a merged checkpoint. `todo.md` keeps the steps.

## Group E in detail: CometKiwi reward (2026-12-30; built)

COMET needs `numpy<2` and `transformers<5`, so it can't run in verl's environment. It runs as a third process on the GPU, next to
the trainer and vLLM, and scores translations on request.

```
rl_translation.py ── starts ──> rl_score_server.py comet (environment comet_quality, on the GPU through MPS)
                                rl_score_server.py language (environment cpu of dataset_preprocessing: GlotLID)
                          ^ socket file in $TMPDIR
verl's reward workers ── cometkiwi(source, hypothesis, reference) in rl_rewards.py
```

- **Environment:** `comet_quality` of `dataset_preprocessing/`, as it is (torch 2.10, COMET 2.2.7). To be installed in this
  checkout. The weights (2.3 GB) and the encoder's tokenizer are in the Hugging Face cache already.
- **Connection: a Unix socket file in `$TMPDIR`**, not a port on 127.0.0.1 as planned before. No port can be taken by another job
  on the node, and other users can't connect.
- **Server** (`hfmt/rl_score_server.py`, standard library + COMET): one thread per connection puts pairs in a queue; one GPU
  thread takes what is waiting (at most `batch_size`), sorts by length and scores it. It calls the model directly, because
  COMET's `predict` sets up a Lightning trainer on every call. 16-bit weights, as in `comet_quality`. It logs counts and
  seconds, never text.
- **Repeated translations** of a source are scored once: with 8 samples of a short sentence many are identical.
- **An empty translation scores 0** without asking the model, which was never trained to judge one.
- **Failures:** a request that fails or gets no answer in 120 s raises an error. RLTrainer stops the run on that already, so the
  server needs no watchdog. `rl_translation.py` starts it only if the reward needs it, waits until it has scored a test pair, and
  stops it at the end; it also ends by itself when the run is killed.
- **Config:** `reward.comet_model: Unbabel/wmt22-cometkiwi-da`; options `reward/cometkiwi` and `reward/bleu_cometkiwi` (0.35 and 0.65, see data.md).
  `reward.max_source_copy` and `reward.target_language` set the reward of a copied or wrong-language translation to 0.
  A term with weight 0 is computed and logged but doesn't count, so a BLEU run can report CometKiwi too.
  `train.metric_for_best_model: cometkiwi` is allowed when that term is listed.

Steps, each checked before the next:
1. Install and check the environment; score made-up pairs on the GPU.
2. Server alone: equal to `predict`, pairs per second for batch sizes 32, 64, 128, memory.
3. Reward term and `job.sh`, tested in the sandbox with a stand-in model.
4. 5-step runs: `bleu_cometkiwi` on rows with and without references, `cometkiwi` without any. Seconds per step and memory.

| Risk | What we do |
|---|---|
| The model learns to please CometKiwi instead of translating: copied source, wrong language, text added or left out | The two checks above; dev BLEU and chrF stay the best-step metric where references exist; the default mix has BLEU. Text added or left out isn't caught |
| Equal weights, unequal influence: sentence BLEU varies more within a source than CometKiwi, so it would dominate | Measure the spread within a source in step 4 and set the weights from that |
| Processes under MPS aren't isolated: a GPU fault in one can end the others | Accepted; the run can be resumed |
| 16-bit scores differ from 32-bit ones | Measure in step 2; 32-bit if it changes the order of the samples |
| COMET cuts input beyond 512 tokens | Harmless at our lengths; the server counts such pairs and logs the number |

## Group F in detail: difficulty filter (2026-12-30)

Two commands, not three: filtering is part of `data` (decided with the developer).

```bash
bash rl_egs/launch.sh data  exp.yaml                 # dataset.base.parquet, dataset.dev.parquet (as now)
bash rl_egs/launch.sh score exp.yaml                 # a GPU job -> dataset.scores.<score_name>.parquet; prints the distribution
bash rl_egs/launch.sh data  exp.yaml filter=medium   # login node, seconds -> dataset.medium.parquet; then train_parquet: that file
```

**`score`** samples translations with the experiment's checkpoint, instruction, rollout settings and reward.
- Keys `score.samples` (8), `score.max_sources` (100,000; null = all), `score.seed`, `score.name` (default: `run_name`). A random
  subset is enough for large bitext: 200 steps of 64 sources use 12,800.
- vLLM directly, without verl's trainer; prompts from `format_input_prompt`, rewards from `rl_rewards.combine` with its servers,
  so both are the ones training uses. Prompts over `max_prompt_length` are left out and counted.
- The file holds numbers only: `file` and `line` of the source, the reward and each term for every sample. So other weights need no
  new scoring. No translations are kept.
- Written in parts of 5,000 sources, so that a requeued or relaunched job continues.

**`data filter=<option>`** (`rl_conf/filter/<option>.yaml`), all thresholds as shares:
1. `keep_spread: 0.5`: of the scored sources, the half whose samples' rewards vary most (standard deviation).
2. `drop_hardest: 0.1`, `drop_easiest: 0.1`: of those, without the 10 % with the lowest and the 10 % with the highest mean reward.
- So 0.4 of the scored sources remain, whatever the reward. `strict` has `keep_spread: 0.2`, which leaves 0.16: for large bitext. It prints the count, and the reward values the shares correspond to.
- Rows with and without a reference are ranked separately: their rewards have different terms and so different spreads.
- Unscored sources are left out. Missing scores: it stops and names the `score` command. `base`, `dev`, `scores` are refused as names;
  `filter_name=` gives the file another name, for a second checkpoint. Existing files are never overwritten.
- `.info.yaml` records the scores' checkpoint, instruction, reward and seed; `train` warns if its own differ.

| Risk | What we do |
|---|---|
| With 8 samples a spread is a noisy estimate, so part of the selection is luck | Score the kept sources again with another seed: their mean spread must still be clearly above that of all sources |
| A large spread can come from bad data: misaligned pairs, wrong references | `drop_hardest` removes the worst; for raw bitext, run `dataset_preprocessing/` first |
| The filter fits the starting checkpoint; difficulty changes while the model learns | Accepted; score again from the new `model/` for a second round |
| It may not help training | Compare with a run on as many random sources |
