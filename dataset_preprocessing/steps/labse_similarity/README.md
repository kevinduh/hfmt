# `labse_similarity`

The cosine similarity of the two sides' LaBSE embeddings (`sentence-transformers/LaBSE`, not
gated). Background: `features/17_dataset_preprocessing/evidence.md` 3.5.

## Install

1. `bash dataset_preprocessing/install.sh labse_similarity`
2. Download the model on the login node (the top README, "Download the models").
3. Check the environment on a GPU node:

   ```bash
   srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
       dataset_preprocessing/steps/labse_similarity/env/bin/python dataset_preprocessing/steps/labse_similarity/test_step.py
   ```

   A good run ends with `N passed` and has no `skipped:` line. With the real model, made-up correct
   pairs must score above mismatched ones.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

LIMIT_SHARDS=1 bash $launch compute $pipeline labse_similarity     # a pilot shard first
bash $launch compute $pipeline labse_similarity                    # then the rest
```

## Columns

| Column | Type | Meaning |
|---|---|---|
| `cosine` | number, -1 to 1 | cosine similarity of the source's and the target's embedding. No value when a side has no text |
| `input_truncated` | true/false | a side has more than 256 tokens (the model's input), so its end was not read |

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | `sentence-transformers/LaBSE` | the checkpoint's name on the Hugging Face hub. A change makes the stored values stale |
| `batch_size` | 256 | sentences per batch |

## Filters

Conditions on the column. The step has no filter of its own in the pipeline yaml: the filters of
`xcomet_xxl` use it as `labse_similarity.cosine`.

```yaml
- {column: labse_similarity.cosine, at_least: 0.8245}
```

## Report page

`launch.sh report` adds: the cosine by length band, its rank correlation with length, what each
run filter keeps per band, thresholds with the length of what they keep, and the pairs with a side
longer than the model's input.

## Limits

- **JParaCrawl Chinese was already cut at 0.7 with this encoder**, so its rows score high by
  construction.
- Embedding similarity keeps untranslated copies and wrong-language pairs: the CPU steps' filters
  run first.

## Tests

`test_step.py` uses a made-up model in the CPU environment, and the real model in the step's own
environment (step 3 of "Install").
