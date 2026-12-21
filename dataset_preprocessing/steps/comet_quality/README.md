# `comet_quality`

A quality score per pair from a COMET checkpoint that needs no reference. One step folder serves
all checkpoints: each is an entry in the pipeline yaml that names its `model`. Background:
`features/17_dataset_preprocessing/evidence.md` 3.4.

| Step in the yaml | `model` | Parameters |
|---|---|---|
| `cometkiwi22` | `Unbabel/wmt22-cometkiwi-da` | 0.6B |
| `cometkiwi23_xl` | `Unbabel/wmt23-cometkiwi-da-xl` | 3.5B |
| `xcomet_xl` | `Unbabel/XCOMET-XL` | 3.5B |
| `xcomet_xxl` | `Unbabel/XCOMET-XXL` | 10.7B |

## Install

1. Accept the licences of the checkpoints on the Hugging Face account (they are gated), and put
   `export HF_TOKEN=...` into `dataset_preprocessing/local_setting.sh`, which every job sources.
2. `bash dataset_preprocessing/install.sh comet_quality`
3. Download the checkpoints on the login node (the top README, "Download the models").
4. Check the environment on a GPU node:

   ```bash
   srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
       dataset_preprocessing/steps/comet_quality/env/bin/python dataset_preprocessing/steps/comet_quality/test_step.py
   ```

   A good run ends with `N passed` and has no `skipped:` line. With the real model, made-up correct
   pairs must score above mismatched ones, and half precision must agree with full.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

LIMIT_SHARDS=1 bash $launch compute $pipeline cometkiwi22     # a pilot shard first
bash $launch compute $pipeline cometkiwi22                    # then the rest
```

Add `--gres gpu:l40s:1` when the a100s are busy.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `score` | number | the model's score of the pair. No value when a side has no text |
| `input_tokens` | whole number | the length of the pair in the model's tokens, before any cut |
| `input_truncated` | true/false | the pair is longer than the model's input (512 tokens), so it was scored without the end of its source |

xCOMET also returns error spans; only the score is stored.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | (required) | the checkpoint's name on the Hugging Face hub |
| `batch_size` | 64 | pairs per batch |
| `precision` | `half` | `half`: 16-bit weights on a GPU; `full`: 32-bit. If a checkpoint fails the check in half precision, set `full` |

A change of `model` or `precision` makes the stored scores stale. Give another checkpoint a new
step name instead, so both columns exist.

## Filters

Conditions on the columns, of this step and of others:

```yaml
roughly_one_million:
  input: language_id/jpn_cmn
  keep:
    - {column: score, at_least: 0.5625}
```

Choose the thresholds on our own data, on the report page: they do not transfer between language
pairs. No filter drops truncated pairs unless it says `{column: input_truncated, equals: false}`.

## Report page

`launch.sh report` adds, per COMET step (needs `length_statistics` on the same rows): the score by
length band, its rank correlation with length, what each run filter keeps per band, thresholds
with the length of what they keep, and the pairs longer than the model's input.

## Limits

- None of these models was trained on Japanese-Chinese (`evidence.md` 3.4). Use the scores to rank
  our rows, not as absolute quality.
- They score longer segments lower; the report page shows how much.
- They keep wrong-language pairs and copies, so the CPU steps' filters run first.

## Tests

`test_step.py` uses a made-up model in the CPU environment, and the real model in the step's own
environment (step 4 of "Install").
