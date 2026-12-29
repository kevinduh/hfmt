# 18_multi_env: measurements

Versions, sizes and scores only; no dataset content.

## Installed environments (group A)

| Env | Installed | Packages | Size | Result |
|---|---|---|---|---|
| `hfmt-core-tfmr-5.8` | 2026-12-28 | 105 locked + pip | 8.0 GB | equal to the lock, `pip check` and `check.py` pass |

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
