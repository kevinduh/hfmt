# 19_verl_setup: measurements

## A. Smoke test (2026-12-30, made-up sentences, `Qwen/Qwen3-0.6B`, GRPO)

`hfmt-verl-0.10`: verl 0.10.0, vLLM 0.34, torch 2.14, transformers 5.18, `sdpa`. Node rack5n08, A100-PCIE-40GB, driver
580.159.04, compute mode Exclusive_Process. 16 sources x 4 samples per step, at most 64 new tokens, vLLM memory share 0.4.

| Job | Result |
|---|---|
| 1501736 | MPS works. Training stopped in step 1: `use_fused_kernels=true` can't compile (nvcc 13.5, CUDA headers 13.0) |
| 1501830 | With `use_fused_kernels=false`: LoRA trains; the full fine-tune ran 5 steps but **collapsed in step 1**, see below |

Job 1501830 (its last line says "PASSED all checks"; the script didn't check for a collapse then):

| | full, lr 1e-4 | LoRA r=8, lr 1e-4 |
|---|---|---|
| reward (chrF) at steps 1..5 | 0.43, 0, 0, 0, 0 | 0.43, 0.50, 0.57, 0.63, 0.68 |
| dev reward, before and after | 0.41, 0.00 | 0.41, 0.84 |
| mean answer length, tokens | 11.7, then 1 | 11.7 to 13.4 |
| KL of the first update | 4.57 | -0.005 |
| trainer/vLLM probability difference, mean | 0.007 (step 1) | 0.006 to 0.009 |
| seconds per step without saving | 4 to 9 | 6 to 11 |
| trainer's highest GPU memory | 11.5 GB | 8.2 GB |
| checkpoint of one step | 8.4 GB | 4.0 GB |

- Highest CPU memory of the job: 34.6 GB (`MaxRSS`), with 8 CPUs and 64 GB asked for. A 40 GB job would be close to the limit.
- W&B: with `WANDB_CONSOLE=off` neither marker word is in its files. With capture on, the word printed by the process that
  calls `wandb.init` is found (control). The word printed by the reward processes was not found in either run.
- The exports load in `hfmt-core-tfmr-5.18`; in the LoRA one exactly the 56 `q_proj`/`v_proj` weights changed.
- **Suspected cause of the collapse: the learning rate** (1e-4; the run of 2026-11-25 used 1e-6). Trainer and vLLM agree, and the
  exported model gives an empty answer too, so the weights themselves went bad, not their copy to vLLM. Not confirmed until a run
  with a lower rate, everything else the same, doesn't collapse.

## Group D on an H200 (2026-12-30)

- **Agreement of vLLM and the trainer** (`training/rollout_probs_diff_mean`): 0.003 on the merged Qwen3.5-2B (padded batches), 0.006
  on Qwen3-0.6B (control).
- **Step 0 against SFT's own dev decoding** of the same weights: BLEU 65.90 / 65.87, chrF 73.50 / 73.44.
- **Qwen3-0.6B, LoRA, 5 steps at 1e-5:** dev BLEU 46.99 to 50.46.
- **Resume:** step 10 evaluated again after a cancellation: BLEU 66.00 both times.
- **Time:** about 20 s per step (64 sources x 8, Qwen3.5-2B), start-up 4 to 5 minutes, evaluation 11 s, checkpoint 12 to 33 s.
- **Full fine-tune, 5 steps on made-up sentences** (job 1501830's collapse at 1e-4): no collapse at 1e-5 (dev reward 0.41 to 0.84, but KL up
  to 0.30 in one step) or 1e-6 (0.41 to 0.74, KL below 0.01). So the learning rate was the cause; start full runs at 1e-6.
- **`check_trainer.sh`:** all 8 checks passed; W&B's offline files hold scores and no text.
- **`p19d_short`** (40 steps, LoRA, 1e-5, BLEU reward), best step 30: dev BLEU 65.90 to 66.42; the same `model/` decoded by hfmt: 66.39.
  Test, both decoded by hfmt: BLEU 67.49 to 67.96, chrF 74.48 to 74.85.
- **`comet_quality` environment** on the H200 (its own tests, made-up pairs): correct pairs score 0.860, mismatched ones 0.544; 16-bit
  against 32-bit scores differ by at most 0.0013.
- **`p19d_trial`** (job 1502273, 200 steps, LoRA, BLEU reward; one run each). Test, all decoded by hfmt:

  | | best step | dev BLEU | test BLEU | chrF | bleu_13a | TER |
  |---|---|---|---|---|---|---|
  | before RL | | 65.9 | 67.49 | 74.48 | | |
  | lr 1e-5 | 80 | 66.57 | 68.26 | 74.85 | 61.93 | 28.59 |
  | lr 1e-4 | 40 | 66.40 | 68.41 | 74.98 | 62.25 | 28.28 |

  The samples become alike: entropy per token falls from 0.66 to 0.09 (1e-5) and 0.06 (1e-4) by step 200.

## Group E: CometKiwi on an H200 (2026-12-30)

- **`check_scores.py comet`:** the direct call equals COMET's `predict` (512 made-up pairs, largest difference 0.00000). 3,200 pairs
  per second at batch size 64, no faster above; 2.6 GiB.
- **`check_scores.py servers`**, mmtc dev (2,000 rows): CometKiwi of the references 0.803, of the sources as their own translation
  0.734, higher than the reference's in 392 rows. GlotLID calls 2 references and 1,937 of 1,981 checked sources "not English".
  Overlap of reference and source (chrF): median 0.30, 99 % 0.74; 10 references are above 0.8.
- **`check_comet_runs.sh`:** 5 steps each of BLEU + CometKiwi with a third of the references missing, CometKiwi without any, and
  `rl_grpo_cometkiwi.yaml` from the merged Qwen3.5-2B: all finish, no server is left. The last one: about 25 s per step (20 s without
  CometKiwi), at most 70.8 GB of GPU memory, of which vLLM's 40 % are 56 GB.
- **Spread among the 8 samples of a source** (320 sources, merged Qwen3.5-2B): sentence BLEU 0.120, CometKiwi 0.064, correlation 0.32.
  So 0.35 / 0.65 gives both the same influence. Of 2,560 samples, 1 was a copy and 26 were in another language.
- **A100, 40 GB** (job 1502343, `rl_grpo_cometkiwi.yaml`, 5 steps): finishes; about 37 s per step. The trainer alone reserves 34 GB, so there is
  little room for longer sentences: then lower `train.max_tokens_per_pass`.

## Group F: difficulty filter on an H200 (2026-12-30)

`check_filter.sh`, mmtc fr-en train (2,485 sources), merged Qwen3.5-2B, reward `bleu_cometkiwi`, 8 samples per source:

- Prompts equal verl's token by token (1,000 of 1,000).
- Scoring: 44 s for 2,485 sources (56 per second), 2 to 3 minutes with start-up; at most 90 GB of GPU memory (vLLM's share is 60 %).
- Scored twice with two seeds: a source's mean reward is reliable (correlation 0.92), its spread isn't (0.38).
- `filter=medium` keeps 995. Their mean spread is 0.103 in the scores they were picked from, 0.084 with the other seed, against
  0.075 for all sources (largest of 2,000 random picks: 0.079). So the filter works, but by 13 %, not the 38 % it seems to.
- 5 training steps on the filtered file finish.
- The same seed again: 2,132 of 2,485 sources get exactly the same rewards, and the mean reward is the same (0.6603). Suspected cause of
  the rest: rounding on the GPU, which depends on how vLLM batches the requests.
- **Stricter beats more samples** (gain in mean spread over all sources, measured with the other seed): keeping the top 50 % 13 %, 30 % 22 %,
  20 % 29 %, 10 % 37 %. Predicted from the correlation of 0.38: 32 samples would raise the 13 % to about 17 %, unlimited samples to about
  20 %. So scoring stays at 8 samples, and `filter=strict` keeps the top 20 % of more sources.

## Group G: Dr. GRPO and DAPO on an H200 (2026-12-30)

- **`algo.clip_ratio` had no effect** before group G: with 0.1 and 0.01 verl's loss still clipped at 0.2.
- `check_algos.sh`, 5 steps each, BLEU reward: both finish. These runs don't show which algorithm trains better.
- **Dr. GRPO** from the merged SFT model: 20 s per step, as GRPO. Gradient norm 0.016 to 0.019, against 0.20 for GRPO's first step.
- **DAPO** from the 1e-4 trial's `model/`: 15 to 24 sources replaced per step, 17 to 25 % of those sampled; the limit of 256 is far off. 21 to 23 s
  per step. Before RL only 0.4 % of the sources have equal rewards (group F's scores), so there DAPO is nearly GRPO.
- **`p19g_compare`** (200 steps each, one run per algorithm, `rl_grpo_cometkiwi.yaml`: BLEU + CometKiwi, LoRA, lr 1e-5, from the merged SFT
  model; dev = mmtc dev, test decoded by hfmt):

  | | best step | dev BLEU | CometKiwi | BLEU at 200 | CometKiwi at 200 | test BLEU | chrF | TER |
  |---|---|---|---|---|---|---|---|---|
  | before RL | | 65.9 | 0.799 | | | 67.49 | 74.48 | |
  | GRPO | 60 | 66.27 | 0.800 | 66.16 | 0.802 | 68.13 | 74.92 | 29.29 |
  | Dr. GRPO | 80 | 66.51 | 0.800 | 66.18 | 0.802 | 68.52 | 75.19 | 28.93 |
  | DAPO | 60 | 66.35 | 0.800 | 66.14 | 0.803 | 68.16 | 74.92 | 29.32 |

  All three finish and are above the starting checkpoint. The differences between them are too small for one run each to rank them. Dev BLEU
  peaks at step 60 to 80, after 2 passes over the 2,485 sources, while CometKiwi rises to the end. Copied and wrong-language translations become
  fewer. About 21 s per step, 80 minutes per run. The runs were made before the term `comet_qe` was renamed `cometkiwi`: their
  saved configs and `dev_scores.jsonl` have the old name.
- **DAPO over a whole run:** replacing grows as the samples become alike, from 1 per step at step 20 to 16 on average over the last 50 steps, at
  most 27; the limit of 256 is never near.

## Group I: RLOO and GSPO on an H200 (2026-12-30)

5 steps each from the merged SFT model, BLEU reward (now also in `check_algos.sh`); all finish, 22 to 27 s per step. They don't show which algorithm
trains better.

| | gradient norm | tokens clipped |
|---|---|---|
| RLOO | 0.027 to 0.037 | 0 to 0.07 % |
| GSPO, clip range 0.2 | 0.23 to 0.27 | 0 |
| GSPO, 3e-4 below and 4e-4 above | 0.18 to 0.21 (steps 1 to 4) | 32 to 36 % |

- **RLOO is Dr. GRPO times a number** within an update (tested with verl's own functions), so a comparison of the two isn't worth a run.
- **GSPO's narrow range** is what another framework's documentation (ms-swift) reports for the paper. Suspected, not checked: part of its clipping is
  rounding noise between the log-probs of sampling time and of training, which is of a similar size.
- **After the rename to CometKiwi:** `rl_grpo_cometkiwi.yaml`, 5 steps with the real scoring server, finishes; dev CometKiwi 0.798 before RL, as before.
