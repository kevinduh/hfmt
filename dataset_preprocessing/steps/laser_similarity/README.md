# `laser_similarity`

The cosine similarity of the two sides' LASER embeddings (LASER2, with `laser_encoders`).
Background: `features/17_dataset_preprocessing/evidence.md` 3.5. It is an initial pass, not a
requirement: if its environment cannot be made to work, the step is dropped and nothing else changes.

## Columns

| Column | Type | Meaning |
|---|---|---|
| `cosine` | number, -1 to 1 | cosine similarity of the source's and the target's embedding. No value when a side has no text |

LASER2 is a recurrent network without an input limit, so there is no truncation column.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | `laser2` | the only model the step knows (LASER3 has one encoder per language and none for Japanese or Chinese); it is the step's fingerprint |
| `batch_tokens` | 12000 | tokens per batch, as in LASER's own embedding script |

## Setup

1. `bash dataset_preprocessing/install.sh laser_similarity`. Of the environments this is the one
   most likely to fail: `laser_encoders` needs fairseq 0.12.2, which is from 2022.
   `environment.yaml` says why each pin is there.
2. Check the install:
   `dataset_preprocessing/steps/laser_similarity/env/bin/python dataset_preprocessing/steps/laser_similarity/test_step.py`.
   With the real model, made-up correct pairs must score above mismatched ones.
3. A pilot shard: `LIMIT_SHARDS=1 bash dataset_preprocessing/launch.sh compute <yaml> laser_similarity`.
   The first task downloads the model (three files) into `~/.cache/laser_encoders` unless it is
   there already (the top README, "Models").

## Filters

The default ones: conditions on columns. The pipeline yaml has none.

## Report

`launch.sh report` adds: the cosine by length band, its rank correlation with length, what each
run filter keeps per band, and thresholds with the length of what they keep.

## Limits

- **Half the rows (CCMatrix, WikiMatrix) were mined with LASER margin scores**, so the score is
  partly circular on them.
- **Plain cosine is the weak form.** Mining uses a margin against each side's nearest neighbours,
  which is out of scope here.
- LASER misses untranslated copies and wrong-language pairs: the CPU steps' filters run first.
- `laser_encoders` tokenises one sentence at a time in Python, so the CPU may set the speed, not the GPU.
