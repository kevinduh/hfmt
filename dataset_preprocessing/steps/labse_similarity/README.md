# `labse_similarity`

The cosine similarity of the two sides' LaBSE embeddings (`sentence-transformers/LaBSE`, 0.47B
parameters, Apache 2.0, not gated). Background: `features/17_dataset_preprocessing/evidence.md` 3.5.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `cosine` | number, -1 to 1 | cosine similarity of the source's and the target's embedding. No value when a side has no text |
| `input_truncated` | true/false | a side has more than 256 tokens (the model's input, with the two tokens around the text), so its end was not read |

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | `sentence-transformers/LaBSE` | the checkpoint's name on the Hugging Face hub; it is the step's fingerprint |
| `batch_size` | 256 | sentences per batch |

## Setup

1. `bash dataset_preprocessing/install.sh labse_similarity`
2. A pilot shard: `LIMIT_SHARDS=1 bash dataset_preprocessing/launch.sh compute <yaml> labse_similarity`.
   The first task downloads the checkpoint into the Hugging Face cache (`HF_HOME`).

## Filters

The default ones: conditions on columns. The pipeline yaml has none: there is no default threshold.
Papers cut at 0.5 to 0.7 and one keeps 0.4 to 0.9; those are where to start reading the page.

```yaml
at_least_half:
  input: language_id/jpn_cmn
  keep:
    - {column: cosine, at_least: 0.5}
```

## Report

`launch.sh report` adds the same sections as for `comet_quality`, for `cosine`: the cosine by
length band, its rank correlation with length, what each run filter keeps per band, thresholds
with the length of what they keep, and the pairs with a side longer than the model's input.

## Not shown yet: to check on the cluster

Nothing in this step has run: the sandbox has no GPU and no torch. After the install:

1. **The environment imports**: `steps/labse_similarity/env/bin/python -c "import sentence_transformers, torch; print(torch.cuda.is_available())"`.
2. **`python dataset_preprocessing/steps/labse_similarity/test_step.py`** inside the environment:
   made-up correct pairs must score above mismatched ones, and `input_truncated` must be true only
   for the made-up long line.
3. Rows per second from the pilot's log.

## Limits

- **JParaCrawl Chinese (17 % of the rows) was already cut at 0.7 with this encoder**, so its rows
  score high by construction.
- Embedding similarity keeps untranslated copies and wrong-language pairs: the CPU steps' filters
  run first.
- Pairs above a threshold "may still be noisy" ([LaBSE22]).
