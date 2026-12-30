# 18_multi_env: measurements

Versions, sizes and scores only; no dataset content.

## Installed environments (group A)

| Env | Installed | Packages | Size | Result |
|---|---|---|---|---|
| `hfmt-core-tfmr-5.8` | 2026-12-28 | 105 locked + pip | 8.0 GB | equal to the lock, `pip check` and `check.py` pass |
| `hfmt-core-tfmr-5.18` | 2026-12-29 | 115 locked + pip | 8.0 GB | the same; the five test scripts pass in it |
| `hfmt-verl-0.10` | 2026-12-29 | 261 locked + pip | 11 GB | equal to the lock, `pip check` and `check.py` pass |
| `hfmt-verl-0.10-full` | 2026-12-29 | 300 locked + 4 from `build.sh` + pip | 12 GB | the same; 44 minutes on a CPU node with 40 cores, compiling included |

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

## `hfmt-verl-0.10` (group F)

verl 0.10.0, vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.18.0. `check_generate.sh`, job 1495440 on an A100 (40 GB), 8 made-up
sentences, greedy, bf16; checkpoint: a Qwen3.5-2B LoRA run trained and merged in `hfmt-core-tfmr-5.18`.

| | env | outputs equal to the control | BLEU |
|---|---|---|---|
| Transformers, sdpa (control) | `hfmt-core-tfmr-5.18` | | 82.77 |
| Transformers, sdpa | `hfmt-verl-0.10` | 8 of 8 | 82.77 |
| vLLM | `hfmt-verl-0.10` | 8 of 8 | 82.77 |

- Prompt token ids are identical. Eight sentences show that it works, not that scores are equal on a test set.
- The job was submitted with the core env's CUDA 12.8 and NCCL modules on `LD_LIBRARY_PATH`. In the verl env they are gone from
  it, and every CUDA library the process loaded (cuBLAS, cuDNN, NCCL, ...) is the env's own, CUDA 13 (one harmless
  exception on an H100: group G).
- vLLM took about 4 minutes to start (profiling, compiling, CUDA graphs), for seconds of decoding.
- An earlier try (job 1495401, rack10n07) failed in all three runs, the control included: "No CUDA GPUs are available" for
  10 minutes. A small test on the same node worked later, so the cause is unknown; it isn't specific to the verl env.
- W&B console capture: with `modules.sh`'s `WANDB_CONSOLE=off`, an offline test run started as verl starts it holds none of the
  printed text; without it, the text is in `output.log`. Whether the setting reaches verl's Ray processes is to be checked with
  the first verl run.
- Not tested: verl training; several GPUs; vLLM with its engine in a second process, which is its default (the check runs it
  in one process).

**Suspected problem for the RL feature (untested):** our GPUs are in exclusive-process mode, one process per GPU. verl's
`trainer_sync.py` says "Trainer and rollout are colocated": if those are two processes on one GPU, the second can't use it. To
test first, with a tiny run. Possible ways out: `trainer_separate_async.py` with hybrid replicas off (separate GPUs for each), or
asking the admins about the mode.

## `hfmt-verl-0.10-full` (group G)

Every package of `hfmt-verl-0.10` at the same version, 39 more from PyPI, and: flash-attn 2.8.3, NVIDIA apex (tag 26.09, commit
8a6508aa) and transformer-engine-torch 2.20.2 compiled from sources with checked hashes, and megatron-bridge 0.6.2. megatron-core
is 0.19.2, the version verl's `pyproject.toml` pairs with that bridge. Both stages worked.

**Compiling** needs the CUDA 13.1 compiler (`cuda/toolkit/13.1.2-1`) but no GPU, so it runs on a CPU node. Changes needed:
flash-attn is compiled as C++20 instead of 17 (torch 2.14's headers require it); apex's refusal of CUDA 13.1 for a torch built
with 13.0 is relaxed to the major version; transformer-engine takes its headers from the env's NVIDIA packages.
megatron-bridge's own requirements (transformers<=5.12.1, wandb==0.29.0, ...) are removed from its metadata, as verl does itself.

The verl project also has these packages prebuilt. Not used: its transformer-engine needs glibc 2.38 (the cluster has 2.34), and
for the others no hash is published to check a download against.

**Checks** on an H100 (jobs 1495825 and 1495826), submitted with the core env's modules loaded:

| | env | outputs equal to the control | BLEU |
|---|---|---|---|
| Transformers, sdpa (control) | `hfmt-core-tfmr-5.18` | | 82.77 |
| Transformers, `flash_attention_2` | `hfmt-verl-0.10-full` | 8 of 8 | 82.77 |
| vLLM | `hfmt-verl-0.10-full` | 8 of 8 | 82.77 |

- The same 8 made-up sentences and the same outputs as in group F.
- `check.py` on the GPU: flash-attn equals torch's attention, apex's LayerNorm equals torch's, apex's FusedAdam updates weights,
  transformer-engine's Linear equals torch's within 2e-3 (it uses TF32 for float32: error 1.7e-4, the same as torch's own TF32; in
  bf16 there is no difference). It passed on an A100 with the trial build and on an H100 with the installed env.
- Two libraries can come from the cluster's CUDA 13.1 folder (`/usr/local/cuda`, on every node's system library list): on the H100
  vLLM's FlashInfer tuning opened its cuBLAS, only to read the version number (`_get_cublas_version`; reproduced in both verl
  envs), and transformer-engine looks there first for nvrtc and cuRAND (read in its code). Same major version as the env's.
- Not tested: a model running on the Megatron backend, conversion with megatron-bridge, several GPUs, verl training.
