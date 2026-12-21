# `laser_similarity`

The cosine similarity of the two sides' LASER embeddings (LASER2, with `laser_encoders`).
Background: `features/17_dataset_preprocessing/evidence.md` 3.5.

## Install

1. `bash dataset_preprocessing/install.sh laser_similarity`. `laser_encoders` needs fairseq 0.12.2,
   which is from 2022; `environment.yaml` says why each pin is there.
2. Download the model on the login node (the top README, "Download the models").
3. Check the environment on a GPU node:

   ```bash
   srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
       dataset_preprocessing/steps/laser_similarity/env/bin/python dataset_preprocessing/steps/laser_similarity/test_step.py
   ```

   A good run ends with `N passed` and has no `skipped:` line. With the real model, made-up correct
   pairs must score above mismatched ones.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

LIMIT_SHARDS=1 bash $launch compute $pipeline laser_similarity     # a pilot shard first
bash $launch compute $pipeline laser_similarity                    # then the rest
```

## Column

| Column | Type | Meaning |
|---|---|---|
| `cosine` | number, -1 to 1 | cosine similarity of the source's and the target's embedding. No value when a side has no text |

LASER2 has no input limit, so there is no truncation column.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | `laser2` | the only model the step knows. A change makes the stored values stale |
| `batch_tokens` | 12000 | tokens per batch |

## Filters

Conditions on the column. The step has no filter of its own in the pipeline yaml: the filters of
`xcomet_xxl` use it as `laser_similarity.cosine`.

## Report page

`launch.sh report` adds: the cosine by length band, its rank correlation with length, what each
run filter keeps per band, and thresholds with the length of what they keep.

## Limits

- **CCMatrix and WikiMatrix were mined with LASER margin scores**, so the score is partly circular
  on them.
- **Plain cosine is the weak form.** Mining uses a margin against each side's nearest neighbours,
  which is out of scope here.
- LASER misses untranslated copies and wrong-language pairs: the CPU steps' filters run first.
- `laser_encoders` tokenises one sentence at a time in Python, so the CPU may set the speed.

## Tests

`test_step.py` uses a made-up model in the CPU environment, and the real model in the step's own
environment (step 3 of "Install").
