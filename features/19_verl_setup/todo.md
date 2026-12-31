# 19_verl_setup: todo

Status: **complete** (2026-12-31), except group H (PPO), which is deferred: its open boxes stay open.

From `plan.md` (v5, final). "[cluster]" = needs Slurm or a GPU; the developer runs it with commands given here at that time.
Tests use made-up sentences only, and send nothing to W&B. Order: A to E in sequence; F and G each need only D; H is deferred.

## A. Smoke test of verl on our grid (plan "What we know already", §5, §7)

Not product code: scripts stay in this folder.

- [x] `check_verl.py`: writes 64 made-up sentence pairs in verl's parquet format; a chrF reward; the checks below.
- [x] `check_verl.sh` (sbatch, one A100, `hfmt-verl-0.10`): unset `ROCR_VISIBLE_DEVICES`; start MPS in `$TMPDIR`; test two
      processes on the GPU at once; `RAY_ADDRESS=local`; Ray's files in `$TMPDIR`; stop MPS at the end.
- [x] It runs 5 GRPO steps of Qwen3-0.6B with `sdpa`, full and LoRA, with `save_contents` including `hf_model`.
- [x] W&B check: W&B offline, then search its folder for two marker words: one in the sentences, one printed by the process
      that calls `wandb.init` (the one whose console W&B captures).
- [x] Checked without a GPU: the helpers on cases that must pass and must fail; verl's own config validation of both runs.
- [x] [cluster] First run (job 1501736, A100, 2026-12-30): MPS and vLLM's generation work; training stopped at the first
      log-prob computation, because `use_fused_kernels=true` (verl's default) compiles with an `nvcc` (13.5) that doesn't match
      the env's CUDA headers (13.0). Now off in `check_verl.sh`.
- [x] [cluster] Second run (job 1501830, A100): LoRA is right; the full fine-tune collapsed in step 1. Numbers in `data.md`.

**Done when**
- [x] [cluster] Both runs finish 5 steps; LoRA learns. The full fine-tune's collapse is moved to D (developer, 2026-12-30). Control: without MPS, a second process on the GPU fails with "busy or unavailable"
      (a small test; that verl itself fails without MPS is known from the run of 2026-11-25).
- [x] [cluster] The marker word is not in the W&B folder; with `WANDB_CONSOLE` unset it is (control, the LoRA run).
- [x] [cluster] Both `hf_model` exports load in `hfmt-core-tfmr-5.18` and generate; in the LoRA one
      exactly the `q_proj` and `v_proj` weights differ from the base.

## B. Config and launcher (plan §1, §2, §5)

- [x] `hfmt/rl_config.py`: schema (types only) and `check_config`. Reuses `SlurmConfig` and `WandbConfig`; its own data block
      allows `null` in `trg` lists.
- [x] `rl_conf/config.yaml` and first options: `algo/grpo`, `reward/{bleu,chrf}`, `train/default`, `lora/{none,default}`.
      Slurm defaults from A's measurements.
- [x] Checks: V100 refused; adapter folder as `checkpoint` refused, with the merge command; `verl:` block refuses
      `trainer.logger`, `log_val_generations`, `rollout.trace`; `instruction` compared with the SFT run's (warning).
- [x] `hfmt/rl_grid.py`: grids, run folders, `rl_run_config.yaml`, `git_rev`; imports `grid.py`'s helpers.
- [x] `rl_egs/launch.sh` (`data|score|filter|train`, `LOCAL=1`, `DRYRUN=1`) and `rl_egs/job.sh` (A's GPU setup, `trap` to stop
      MPS; the COMET server joins it in E). `data`, `score` and `filter` say "not built yet" until C and F; `train` runs only
      with `DRYRUN=1` until D.
- [x] `rl_egs/mmtc/fr-en/`: `dataset.yaml`, `local_setting.sh.example`, `rl_grpo.yaml`.
- [x] `.gitignore`: `rl_egs/**` parquet, `.info.yaml`, `local_setting.sh`; experiment yamls as for `egs/`.
- [x] Added while building: an experiment is refused when its run folder already has `checkpoints/` or `model/` (verl would
      silently continue the old run); a warning for a full fine-tune with a learning rate above 1e-5 (see A).
- `job.sh` was tested with stand-ins for the GPU tools; D runs it on a GPU for the first time.

**Done when**
- [x] `test_rl_grid.py` passes: the example composes; a 2x2 grid gives 4 folders; each refusal above is triggered once and a
      valid config passes.
- [x] `test_grid.py` and `test_run_status.py` pass unchanged; `git diff main -- hfmt/grid.py hfmt/hydra_config.py conf egs` is
      empty; no core module imports `rl_*`.
- [x] `run_status.py` on a folder with an RL run doesn't list it.
- [x] `git status --ignored` shows made-up parquet and info files as ignored.

## C. Parquet files and rewards (plan §3, §4)

- [x] `rl_data.py` conversion: `dataset.base.parquet`, `dataset.dev.parquet`, `.info.yaml`. Rows without a source are dropped
      and counted; unequal line counts are an error; an existing file is refused.
- [x] Optional references: `null` in `trg`, empty lines; the count is printed.
- [x] Dataset class for `data.custom_cls` (in `hfmt/rl_trainer.py`, which needs verl): prompt from `format_input_prompt` + `instruction`; `require_reference` (training and
      dev rows). `CHAT_TEMPLATE_KWARGS` is a verl setting, so D passes it.
- [x] `rl_rewards.py`: `sentence_bleu`, `chrf`, `length_ratio`; weighted sum; terms skipped without a reference; custom
      `file.py:function`; numbers only.
- [x] Check before launch that every row has a usable term.
- [x] `launch.sh data` works; `max_prompt_length` raised to 1024 (Tiny Aya's template takes 370 tokens around a source).
- Not covered: Qwen3.5 with its image processor (its file isn't in the local Hugging Face cache; `model_merged/` has none).

**Done when**
- [x] `test_rl_data.py`: a made-up set with all, some and no references gives the expected rows and counts.
- [x] `test_rl_rewards.py`: values equal hand-computed ones; perfect copy scores 1, empty output 0; with one reference missing,
      the weights are rescaled as computed by hand; a BLEU-only reward on it is refused with the right count.
- [x] `test_rl_trainer.py`: prompt token ids from verl's path equal `mt_model`'s for Qwen3.5, Gemma 3 and Tiny Aya (login node, verl env).
- [x] The real mmtc fr-en conversion has 2,485 training and 2,000 dev rows, and a second run changes nothing.

## D. GRPO end to end (plan §2, §4, §6, §7)

- [x] Remove the "training is not built yet" lines from `rl_egs/launch.sh`.
- [x] `rl_translation.py`: one function maps our config to verl's; logger set explicitly; `use_fused_kernels=false` (see A); `use_remove_padding=false` when the
      checkpoint has `linear_attention` layers; base in fp32; `env`'s attention setting.
- [x] Dev outputs per eval; corpus BLEU/chrF with `mt_model.score` on rows with a reference; scores in a local file, one metrics
      file per attempt, and aggregate scores to W&B if enabled.
- [x] How verl averages dev terms that some rows lack: over the rows that have them (`test_rl_trainer.py`).
- [x] verl's data settings as in `test_rl_trainer.py`. `filter_overlong_prompts=true` above all: verl's config has it off, and
      then one prompt over `max_prompt_length` stops the training with an error. Log how many rows it drops, dev included.
- [x] Best step: keep the best and latest checkpoint only (verl saves before it evaluates, so prune at the next save); at the end
      move the best to `model/`, with `training_info.yaml` and tokenizer.
- [x] `decode.yaml` in the run folder (replaced by `launch.sh inf` in group J).
- [x] A failed sample (reward error, generation error) or a missing dev sentence stops the run: verl logs it and goes on.
- [x] Resume, after a requeue and by launching `rl_run_config.yaml`; an incomplete last checkpoint is skipped.
- [x] [cluster] Before the first full fine-tune: `FULL_LRS="1e-5 1e-6" sbatch features/19_verl_setup/check_verl.sh`. Suspected
      cause of the collapse in job 1501830: learning rate 1e-4. Until then use LoRA, and don't default full runs to 1e-4.
- [x] [cluster] A short run from `p18dtest_qwen_lora_s42_518/model_merged` on mmtc fr-en, `wandb.enabled=false`.
- [x] Docs: README section, `CLAUDE.md`, `decisions.md`.
- [x] `check_run.py`: prints what the cluster checks below need, numbers only.

**Done when**
- [x] `test_rl_trainer.py`: every key the mapping sets exists in the installed verl's config; W&B's files (offline) hold no
      dev text. `test_rl_translation.py`: the best-step choice and pruning are right on made-up score series, including one that falls and recovers.
- [x] [cluster] vLLM's and the trainer's log-probs agree on the merged Qwen3.5 checkpoint (`training/rollout_probs_diff_*`), as
      on Qwen3-0.6B (control).
- [x] [cluster] `launch.sh inf <run>/decode.yaml` works, and the dev BLEU of `model/` decoded there is within 1.0 of the best
      step's.
- [x] [cluster] A run cancelled and resumed continues at the right step and keeps its earlier metrics.
- [x] [cluster] At most two checkpoints exist during the run.
- [x] [cluster] A longer trial reports test BLEU/chrF next to its starting checkpoint's, decoded the same way. (Better scores
      are not required: mmtc is a trial.)

## E. CometKiwi (plan §4)

- [x] [cluster] Install `comet_quality` (`dataset_preprocessing/install.sh`), with the checks of `CLAUDE.md` in their order.
- [x] `rl_score_server.py`: `wmt22-cometkiwi-da` (name in the config) and GlotLID; batches requests; listens on a Unix socket; logs no
      text.
- [x] `rl_translation.py` starts it when the reward needs it, waits until it answers, and stops it at the end; its death fails the job.
- [x] `cometkiwi` reward term; `reward/{cometkiwi,bleu_cometkiwi}` options; CometKiwi as a best-step metric.
- [x] Checks for copied and wrong-language translations; weights of `bleu_cometkiwi` from the measured spread; docs.
- [x] [cluster] Measure memory and seconds per step on one A100 (job 1502343): fits in 40 GB with vLLM's share of 0.4, so it stays.

**Done when**
- [x] Server test with a stand-in model: concurrent requests get their own scores, in order; an error reaches the caller.
- [x] [cluster] Server scores equal COMET's own `predict` on made-up pairs, and a good translation beats a wrong one.
- [x] [cluster] A 5-step `bleu_cometkiwi` run finishes on one A100 with a set that mixes rows with and without references, and a
      `cometkiwi` run with a set that has none.
- [x] [cluster] No server process is left after the job, also after `scancel` (a cancelled job step on the H200: no process, 0 MiB).
- Done on an H200 with `check_comet_runs.sh`: both 5-step runs, memory, seconds per step. On the A100 only `rl_grpo_cometkiwi.yaml` ran
  (all rows with references); the mixed set and the one without references ran on the H200 only.

## F. Difficulty scoring and filter (plan "Group F in detail")

- [x] Schema and yaml: `score.{samples,max_sources,seed,name}`; `rl_conf/filter/medium.yaml` with `keep_spread`, `drop_hardest`,
      `drop_easiest`.
- [x] `launch.sh score` in `hfmt/rl_data.py`: random subset, vLLM sampling, rewards with the scoring servers, parts of 5,000 sources, resume;
      numbers only in the file.
- [x] `launch.sh score` through `rl_grid.py` and `job.sh score`; prints the distribution of mean and spread, per term.
- [x] `launch.sh data filter=<option>` in `rl_data.py`; `filter_name`; reserved names refused.
- [x] Training warns when its checkpoint, instruction or reward differs from the filtered file's; a missing filtered file
      names the command that makes it.
- [x] Docs: README, `CLAUDE.md`.

**Done when**
- [x] `test_rl_filter.py`: made-up scores give exactly the rows picked by hand, also with and without references mixed; the counts
      equal the shares; other thresholds and other term weights need no new scoring.
- [x] `test_rl_filter.py` with a stand-in for vLLM: every sample's score belongs to its source; the same seed gives the same subset;
      a job cut off after one part continues and gives the same file.
- [x] [cluster] Prompts sent to vLLM equal training's token by token; the mean reward on mmtc is close to training's step 1.
- [x] [cluster] The kept sources, scored again with another seed, have a larger mean spread than all sources.
- [x] [cluster] A filtered file trains for a few steps. Sources per second measured.
- 8 samples per source stay: a stricter filter gains more than more samples (data.md). Open: whether a filtered file trains better than as many random
  sources.

## G. Dr. GRPO and DAPO (plan §4)

- [x] `algo/drgrpo.yaml`, `algo/dapo.yaml`; a limit on DAPO's resampling, so that a group filter can't loop forever.
- [x] Docs: when to use which, one line each in the option files and README.
- [x] Fix: `algo.clip_ratio` had no effect, because verl's loss reads `clip_ratio_low`/`_high` (0.2 in its config). Runs so far used 0.2.

**Done when**
- [x] A small test calls verl's own advantage and loss functions with each option's settings; the results equal hand-computed
      values and differ from `grpo`'s.
- [x] A made-up queue where every source has equal rewards: DAPO stops at its limit.
- [x] [cluster] 5 steps of each finish (`check_algos.sh`, H200).
- [x] [cluster] 200 steps of each, with test decodes (`p19g_compare`, data.md).

## I. RLOO and GSPO (plan §4; added on 2026-12-30)

- [x] `algo/rloo.yaml`, `algo/gspo.yaml` and their settings in `verl_settings`; docs.
- [x] GSPO's clip range: 0.2, which never clips, as GRPO's hardly does; the narrow range is documented, and which trains better is not tested.

**Done when**
- [x] verl's own advantage and loss functions give the hand-computed losses with both options; GSPO clips by a translation's mean ratio
      where GRPO clips single tokens; RLOO's loss is a fixed multiple of Dr. GRPO's.
- [x] [cluster] 5 steps of each finish (H200).

## J. Inference from the RL launcher (added on 2026-12-31)

- [x] `rl_egs/launch.sh inf <run folder>/rl_run_config.yaml` -> `<run folder>/inf/<inf_name>/`; `rl_grid.main_inf`.
- [x] Training no longer writes `decode.yaml`; docs.

**Done when**
- [x] `test_rl_translation.py`: the job decodes `model/`, not the starting checkpoint, in the core env, with the run's prompt and
      length settings; unfinished runs, experiment yamls and grids are refused.
- [ ] [cluster] On `rl_grpo_cometkiwi_aya` it gives the same `scores.json` numbers as `egs/launch.sh inf <run>/decode.yaml`.

## H. PPO (plan F6): deferred on 2026-12-30

Not being built; the reasons are in `plan.md`, "Out of scope". The steps stay here in case it is taken up again.

- [ ] `algo/ppo.yaml` with `env: hfmt-verl-0.10-full`; critic settings.
- [ ] Refuse checkpoints whose model type has no token-classification class, with a clear message.

**Done when**
- [ ] [cluster] 5 steps finish on a supported model; the critic's loss is logged.
- [ ] The refusal is tested with our merged Qwen3.5 checkpoint's config.
