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

1. `bash dataset_preprocessing/install.sh laser_similarity`
2. A pilot shard: `LIMIT_SHARDS=1 bash dataset_preprocessing/launch.sh compute <yaml> laser_similarity`.
   The first task downloads the model (three files) into `~/.cache/laser_encoders`.

## Filters

The default ones: conditions on columns. The pipeline yaml has none.

## Report

`launch.sh report` adds: the cosine by length band, its rank correlation with length, what each
run filter keeps per band, and thresholds with the length of what they keep.

## Not shown yet: to check on the cluster

Nothing in this step has run, and its environment is the one most likely to fail: fairseq 0.12.2 is
from 2022. Every pin in `environment.yaml` is suspected from metadata and known reports, not shown:

| Pin | Why it is there (suspected) | What shows it |
|---|---|---|
| `python=3.10` | fairseq 0.12.2 fails to import on Python 3.11 and later (its dataclasses) | `env/bin/python -c "import fairseq"` |
| `pip=24.0` | later pip refuses `omegaconf<2.1`, which fairseq requires | the install itself |
| `c-compiler`, `cxx-compiler` | fairseq has no built package for Python 3.10 and is compiled | the install itself |
| `numpy==1.23.5` | fairseq uses `numpy.float`, removed in numpy 1.24 | `env/bin/python -c "import laser_encoders"` |
| `torch==2.10.0` with fairseq 0.12.2 | untested together; `torch.load` of the model file under torch's newer default (`weights_only`) may be refused | the pilot shard's log |

Also untested: that the core (pyarrow, the worker) runs on Python 3.10 with numpy 1.23.

After the install:

1. `python dataset_preprocessing/steps/laser_similarity/test_step.py` inside the environment:
   made-up correct pairs must score above mismatched ones.
2. Rows per second from the pilot's log. `laser_encoders` tokenises one sentence at a time in
   Python, so the CPU may be the limit.

## Limits

- **Half the rows (CCMatrix, WikiMatrix) were mined with LASER margin scores**, so the score is
  partly circular on them.
- **Plain cosine is the weak form.** Mining uses a margin against each side's nearest neighbours,
  which is out of scope here.
- LASER misses untranslated copies and wrong-language pairs: the CPU steps' filters run first.
