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
