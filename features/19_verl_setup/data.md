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
