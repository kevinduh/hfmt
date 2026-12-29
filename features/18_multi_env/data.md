# 18_multi_env: measurements

Versions, sizes and scores only; no dataset content.

## Installed environments (group A)

| Env | Installed | Packages | Size | Result |
|---|---|---|---|---|
| `hfmt-core-tfmr-5.8` | 2026-12-28 | 105 locked + pip | 8.0 GB | equal to the lock, `pip check` and `check.py` pass |
| `hfmt-core-tfmr-5.18` | 2026-12-29 | 115 locked + pip | 8.0 GB | the same; the five test scripts pass in it |

## Launch path in `hfmt-core-tfmr-5.8` (group B)

2026-12-28, one L40S, Qwen3.5-2B, LoRA, 5 steps on the repo's example de-en sentences, W&B off, submitted with
`HFMT_ENV=wrong` in the shell. The run folder was deleted afterwards.

| Launch | Result |
|---|---|
| `sft` | finished in 1:28, `model_dev_check: ok` |
| `cpt`, batch 16 | out of memory: 16 packed rows of 1024 tokens is too much (the `synlrl` yamls use 8) |
| `cpt`, batch 2 | finished, `model_dev_check: ok` |
| `merge` of the sft run | finished |
| `inf` of the sft run | predictions byte-identical to those training wrote |

## `hfmt-core-tfmr-5.8` against the old env (group C)

2026-12-28, Qwen3.5-2B, mmtc fr-en, one L40S per run (all on the same node), W&B off. "Old" is the conda env `hfmt` with
the code at `374793a`, run twice (a, b); "new" is this env with the code of group B. The run folders were deleted.

Zero-shot `inf`, 2,000 test sentences: the three prediction files are byte-identical (BLEU 46.79 with the model's
tokenizer, 39.15 with 13a, chrF 61.15, TER 55.01).

LoRA, 50 steps, then test decoding:

| | old a | old b | new |
|---|---|---|---|
| test BLEU, model's tokenizer | 67.58 | 67.38 | 67.40 |
| test BLEU, 13a | 61.41 | 61.19 | 61.22 |
| test chrF / TER | 74.48 / 30.36 | 74.37 / 30.43 | 74.41 / 30.40 |
| dev loss, step 25 | 0.5813 | 0.5805 | 0.5818 |
| dev loss, step 50 | 0.5557 | 0.5549 | 0.5550 |
| `model_dev_check` | ok | ok | ok |

| | a and b | a and new | b and new |
|---|---|---|---|
| test lines that differ | 311 | 293 | 311 |
| largest training loss difference at a step | 0.0130 | 0.0122 | 0.0128 |

Training isn't reproducible bit for bit on the GPU, in the old env either: the first loss is equal in all three runs, the
other 49 differ. The new env stays within the old env's own variation on every number except the dev loss at step 25,
where it is 0.0013 from b (a and b: 0.0008); at step 50 it is back between the two.

## `hfmt-core-tfmr-5.18` against `hfmt-core-tfmr-5.8` (group D)

2026-12-29, mmtc fr-en, W&B off, L40S unless noted. Models: Qwen3.5-2B, Gemma 3 4B it, Tiny Aya global. BLEU is with the
model's tokenizer (`sp_bleu`). **All limits of the plan are met.**

**Prompts** (`check_prompts.py`, made-up sentences): rendered prompts, decoding ids, training ids and labels are identical for
all three models.

**Zero-shot**, 2,000 test sentences (limit: 0.5 BLEU):

| | 5.8 | 5.18 | difference | lines that differ |
|---|---|---|---|---|
| Qwen3.5 | 46.79 | 46.91 | 0.12 | 208 |
| Qwen3.5 on a V100 | 46.64 | 46.89 | 0.25 | 217 |
| Gemma 3 | 6.99 | 6.99 | 0 | 0 |
| Tiny Aya | 23.07 | 23.07 | 0 | 0 |

Gemma 3 and Tiny Aya score low zero-shot because they write more than the translation (TER 464 and 151), in both envs alike.

**LoRA**, 50 steps, effective batch 16, seeds 42 and 43 (limit: env difference no larger than seed difference). Dev BLEU at step 50:

| | 5.8 (42 / 43) | 5.18 (42 / 43) | mean 5.8 -> 5.18 | env difference | seed difference 5.8 / 5.18 |
|---|---|---|---|---|---|
| Qwen3.5 | 65.70 / 65.84 | 65.87 / 65.90 | 65.77 -> 65.89 | 0.11 | 0.14 / 0.03 |
| Gemma 3 | 68.84 / 69.56 | 69.11 / 69.48 | 69.20 -> 69.30 | 0.09 | 0.72 / 0.37 |
| Tiny Aya | 67.92 / 68.17 | 67.94 / 68.23 | 68.05 -> 68.09 | 0.04 | 0.25 / 0.29 |

For Qwen3.5 the env difference is within the seed difference of 5.8 but not that of 5.18, whose two seeds happen to agree.
Test BLEU differs by at most 0.30 between the envs for the same model and seed. `model_dev_check` is ok in all 16 training runs.

Training time and peak allocated memory (seed 42): Qwen3.5 325 -> 250 s, 7.0 -> 4.1 GiB; Gemma 3 528 -> 516 s,
11.6 -> 8.7 GiB; Tiny Aya 798 -> 720 s, 21.7 -> 8.1 GiB. One run each, on a shared node: the times are only indicative.

**Other runs in 5.18** (Qwen3.5):

| Run | Result |
|---|---|
| full fine-tune, 50 steps | best step 25; the weights in `model/` equal `checkpoint-25` and not `checkpoint-50` (40 of 320 tensors compared). The Trainer's own reload still loads nothing and warns, so `load_checkpoint_weights` is still needed |
| qlora, merged, decoded | test BLEU 66.82, merged 66.78 |
| CPT, 20 steps, `wrapped`, batch 2 | finished, `model_dev_check: ok` |
| cancelled after `checkpoint-25`, resumed | continues at step 26, same learning rates; losses within 0.008 of the uninterrupted run (before the cancellation: within 0.011) |

**Saved in one env, decoded in the other** (Qwen3.5 LoRA, test BLEU; own env / other env):

| | adapter | merged model |
|---|---|---|
| saved in 5.8 | 67.50 / 67.49 | 67.48 / 67.44 |
| saved in 5.18 | 67.54 / 67.49 | 67.45 / 67.53 |

5.8 warns that it ignores some config fields of an adapter saved in 5.18 (options of newer LoRA variants, unused here).

`run_status.py` reports no failed check. The run folders were deleted, except `p18dtest_qwen_lora_s42_518`: its merged model is
the checkpoint for group F.
