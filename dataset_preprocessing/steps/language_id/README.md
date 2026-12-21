# `language_id`

The language of each side, by a model (GlotLID) and by its characters, and the script of the
target. Background: `features/17_dataset_preprocessing/evidence.md` 3.3 and A2 to A4.

## Install

It runs in the CPU environment: `bash dataset_preprocessing/install.sh cpu`.

Download the model file (781 MB) once, on the login node, into the work folder:

```bash
source dataset_preprocessing/local_setting.sh
revision=4f3ae7047429cd39a273cd98a64e96b26a3402d7
hf download cis-lmu/glotlid model_v4.bin --revision $revision \
    --local-dir $HFMT_PREPROCESS_WORK_DIR/models/cis-lmu--glotlid/$revision
```

Without it, the first task downloads the file itself; on a node without a network it fails and
prints the command that fetches it.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch compute $pipeline language_id
bash $launch filter  $pipeline language_id jpn_cmn       # after the filter length_statistics/strict
```

A change of the model settings (`model`, `model_file`, `model_revision`) makes the stored values
stale (`--rerun-stale`).

## Columns

The first four exist per side, as `source_...` and `target_...`.

| Column | Type | Meaning |
|---|---|---|
| `<side>_label` | text | the language and script GlotLID gives the line, such as `jpn_Jpan` or `cmn_Hani`. `no_label` for a side without text |
| `<side>_label_probability` | number, 0 to 1 | the probability of that label. No value for a side without text |
| `<side>_kana_characters` | whole number | hiragana and katakana letters in the line |
| `<side>_han_characters` | whole number | Han characters in the line |
| `target_traditional_only_characters` | whole number | characters of the target that exist only in Traditional Chinese |
| `target_simplified_only_characters` | whole number | characters of the target that exist only in Simplified Chinese |
| `target_script` | text | `traditional` when the first count is larger, `simplified` when the second is, `undetermined` when they are equal |

- **GlotLID has one label for Mandarin in either script** (`cmn_Hani`), so the script is decided by
  characters, with OpenCC's tables (`opencc/`). A character that both scripts use counts for neither.
- **The two counts are compared**, so a Simplified line that quotes one Traditional character stays
  `simplified`. A line of shared characters only is `undetermined`.
- **Kana letters** are hiragana, katakana and half-width katakana. The middle dot `・` and the
  long-vowel mark `ー` do not count: both occur in Chinese text.

## Filters

Conditions on the columns, plus one setting:

- `include_traditional` (default `false`): unless it is `true`, rows whose `target_script` is
  `traditional` are dropped. Undetermined rows are kept either way.

The pipeline yaml has one filter, `jpn_cmn`, on the rows `length_statistics/strict` keeps: a source
labelled `jpn_Jpan` and a target labelled `cmn_Hani`, each above a probability threshold, kana and
Han characters in the source, and a target without kana that is not Traditional.

- Kana required in the source drops Japanese titles written in Han characters only.
- A probability threshold costs recall on short lines.

## Report page

`launch.sh report` adds four sections:

- **Labels per dataset**: the three most frequent labels of each side.
- **Script of the target, and kana, per dataset**.
- **Label against characters**: per dataset, the rows where the two disagree.
- **Label and its probability by line length** (needs `length_statistics` on the same rows).

## Limits

- **Japanese against Chinese is the hard case on short lines.** Titles and names are often written
  with the same Han characters in both languages; neither the model nor a character count can tell.
- **A short Chinese line often gets the label of another Chinese variety, or Japanese**, with a
  high probability. `{column: target_label, in: [cmn_Hani, yue_Hani, wuu_Hani, hak_Hani, lzh_Hani]}`
  accepts every Chinese variety.
- **A Traditional line is not always labelled `cmn_Hani`**: some get `yue_Hani`. With
  `include_traditional: true`, accept both labels to keep them.
- **A line without letters gets a label anyway.** The non-letter share of `length_statistics`
  finds such lines.
- **The script is as good as the tables**: they list characters, not words.
- **Text is never converted.** Traditional rows are kept or dropped, not rewritten.

## Tests

`dataset_preprocessing/core/env/bin/python dataset_preprocessing/steps/language_id/test_step.py`
(made-up lines, a made-up model). With `local_setting.sh` sourced and the model file in place, it
also runs a control with the real model; otherwise it prints `skipped:`.
