# `comet_quality`

A quality score per pair from a COMET checkpoint that needs no reference. One step directory for all
checkpoints: each is an entry in the pipeline yaml that names its `model`. Background:
`features/17_dataset_preprocessing/evidence.md` 3.4.

| Step in the yaml | `model` | Parameters |
|---|---|---|
| `cometkiwi22` | `Unbabel/wmt22-cometkiwi-da` | 0.6B |
| `cometkiwi23_xl` | `Unbabel/wmt23-cometkiwi-da-xl` | 3.5B |
| `xcomet_xl` | `Unbabel/XCOMET-XL` | 3.5B |
| `xcomet_xxl` | `Unbabel/XCOMET-XXL` | 10.7B |

## Columns

| Column | Type | Meaning |
|---|---|---|
| `score` | number | the model's score of the pair (source as `src`, target as `mt`). No value when a side has no text |
| `input_tokens` | whole number | the length of the pair in the model's tokens, with the tokens between the sides, before any cut |
| `input_truncated` | true/false | the pair is longer than the model's input, so it was scored without the end of its source |

- **How COMET cuts a long pair** (read in `comet/encoders/base.py` and `unified_metric.py` of
  version 2.2.7, not run): the target and the source are joined, in that order, into one input, and
  the first 512 tokens are kept (the limit of the XLM-R encoders; the step reads it from the loaded
  model). `input_truncated` is true exactly when tokens are lost: `input_tokens` above the limit.
  COMET's own condition is true for one more length (a joined input of exactly 512 tokens), where
  its cut removes nothing.
- **xCOMET** also returns error spans; only the score is stored.
- **A pair with an empty side gets no score.** A model gives an empty target 0.32 to 0.54
  ([Zouhar24]), which would look like a result.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `model` | (required) | the checkpoint's name on the Hugging Face hub |
| `batch_size` | 64 | pairs per batch |
| `precision` | `half` | `half`: 16-bit weights on a GPU (half the memory, faster); `full`: 32-bit. On a CPU it is always 32-bit |

`model` and `precision` are the step's fingerprint: changing one makes the stored scores stale. A
different checkpoint gets a new step name instead, so both columns exist.

## Setup

1. Accept the licences of the four checkpoints on the Hugging Face account (they are gated;
   CometKiwi is CC BY-NC-SA 4.0), and make a token available to jobs: `export HF_TOKEN=...` in
   `dataset_preprocessing/local_setting.sh`, which every job sources. `HF_HOME` in the same file
   moves the download cache.
2. `bash dataset_preprocessing/install.sh comet_quality`
3. A pilot shard: `LIMIT_SHARDS=1 bash dataset_preprocessing/launch.sh compute <yaml> cometkiwi22`
   (add `--gres gpu:l40s:1` when the a100s are busy). The first task downloads the checkpoint.

## Filters

The default ones: conditions on columns. Scores are used for relative cuts on our own data, since
thresholds do not transfer between language pairs:

```yaml
upper_half:
  input: language_id/jpn_cmn
  keep:
    - {column: score, drop_bottom_fraction: 0.5}
```

No default filter drops truncated pairs; `{column: input_truncated, equals: false}` does.

## Report

`launch.sh report` adds to the page of each COMET step (needs `length_statistics` on the same rows):

- **Score by length**: per band of source length and of target length (`report.length_bands`), the
  rows, their share, and the score's mean, median, 10 % and 90 %; a chart per side.
- **Rank correlation (Spearman)** of the score with source length, target length and the length
  ratio, over all rows and per dataset.
- **Per filter that has been run**: the rows in and kept per length band, and the median and 90 %
  length of the input, kept and dropped rows.
- **Thresholds and length**: for each share dropped at the bottom or the top, the threshold, the
  rows kept and the median length of the kept rows.
- **Pairs longer than the model's input**: their count and share in all, per dataset and per
  length band.

## Not shown yet: to check on the cluster

Nothing in this step has run: the sandbox has no GPU and no COMET. After the install, in this order:

1. **The environment resolves and imports**: `steps/comet_quality/env/bin/python -c "import comet, torch; print(torch.__version__, torch.cuda.is_available())"`.
2. **`python dataset_preprocessing/steps/comet_quality/test_step.py`** inside the environment, on a
   GPU node: made-up correct pairs must score above mismatched ones, and `input_truncated` must be
   true exactly for the made-up pair whose tokenised input COMET cuts.
3. **Half precision** (suspected to work, untested): `model.half()` is called on the loaded
   checkpoint, because `predict()` of 2.2.7 has no precision option. The same test compares half
   with full precision; the plan expects agreement to three significant figures. If a checkpoint
   fails or drifts in half precision, set `precision: full` in its entry.
4. **Rows per second and GPU memory** from the pilot's log, for `status` and the plan's R2.

## Limits

- None of these models was trained on Japanese-Chinese, and on WMT24 ja→zh they barely beat a
  baseline that never sees the source (evidence 3.4). Use the scores for relative cuts.
- They score longer segments lower; the report shows how much on our rows.
- They keep wrong-language pairs and copies, so the CPU steps' filters run first.
