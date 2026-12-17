# `language_id`

The language of each side, by a model (GlotLID) and by its characters, and the script of the target.
CPU only: it runs in the shared CPU environment. Background:
`features/17_dataset_preprocessing/evidence.md` 3.3 and A2 to A4.

## Columns

Each of the first four exists per side, as `source_...` and `target_...`.

| Column | Type | Meaning |
|---|---|---|
| `<side>_label` | text | the language and script GlotLID gives the line, such as `jpn_Jpan` or `cmn_Hani`. `no_label` for a side without text |
| `<side>_label_probability` | number, 0 to 1 | the probability of that label. No value for a side without text |
| `<side>_kana_characters` | whole number | hiragana and katakana letters in the line |
| `<side>_han_characters` | whole number | Han characters in the line |
| `target_traditional_only_characters` | whole number | characters of the target that exist only in Traditional Chinese |
| `target_simplified_only_characters` | whole number | characters of the target that exist only in Simplified Chinese |
| `target_script` | text | `traditional` when the first count is larger, `simplified` when the second is, `undetermined` when they are equal |

- **The model** is GlotLID v4 (`model_v4.bin` of `cis-lmu/glotlid` at a fixed revision: the step's
  `model`, `model_file` and `model_revision`), loaded with `fasttext-turbo`, with its full label
  set. Only the first label is kept.
- **GlotLID has one label for Mandarin in either script** (`cmn_Hani`), so the script is decided by
  characters. A character is Traditional-only when OpenCC's Traditional-to-Simplified table
  converts it and never to itself (`這`, `國`), and Simplified-only the same way with the other
  table (`这`, `国`). A character that keeps its form in some uses (`后`, `乾`) counts for neither.
  The tables are in `opencc/` (3,197 Traditional-only and 3,804 Simplified-only characters).
- **The two counts are compared**, so a Simplified line that quotes one Traditional character stays
  `simplified`. A line of characters that both scripts share has 0 and 0 and is `undetermined`.
- **Kana letters** are hiragana, katakana and half-width katakana. The middle dot `・` and the
  long-vowel mark `ー` do not count: both occur in Chinese text.

## Filters

The filters are the default ones (conditions on columns) plus one setting:

- `include_traditional` (default `false`): unless it is `true`, rows whose `target_script` is
  `traditional` are dropped. Undetermined rows are kept either way. It is applied as the condition
  `{column: target_script, in: [simplified, undetermined]}`, so `filter.yaml` records what it
  passes and the report page shows it as ticked boxes.

The pipeline yaml has one filter, `jpn_cmn`, on the rows `length_statistics/strict` keeps:

```yaml
jpn_cmn:
  input: length_statistics/strict
  include_traditional: false    # true keeps the rows whose target is Traditional Chinese
  keep:
    - {column: source_label, equals: jpn_Jpan}
    - {column: target_label, equals: cmn_Hani}
    - {column: target_kana_characters, at_most: 0}
```

Stricter rules need no code, only more conditions, once the report page shows what they cost:

```yaml
    - {column: source_kana_characters, at_least: 1}          # kana required in the source
    - {column: source_label_probability, at_least: 0.7}      # a confidence threshold
    - {column: target_label_probability, at_least: 0.7}
```

Kana in the source would drop Japanese titles written in Han characters only (measured ahead: 9.1 %
of all rows, 42 to 46 % of the two title corpora). A probability threshold costs recall on short
lines; the report shows the probability by line length.

## Running it

```bash
SAMPLE=1 bash dataset_preprocessing/launch.sh compute <yaml> language_id      # the sample first
bash dataset_preprocessing/launch.sh compute <yaml> language_id
bash dataset_preprocessing/launch.sh filter  <yaml> language_id jpn_cmn       # after deduplicate/strict, length_statistics/basic and length_statistics/strict
```

- **The model file (781 MB) is downloaded once**, by the first task that needs it, into
  `<work_dir>/models/cis-lmu--glotlid/<revision>/model_v4.bin` (`work_dir` is
  `$HFMT_PREPROCESS_WORK_DIR`, so the sample and the full pipeline share the file). Tasks that
  start together wait for the one that downloads. On a node without a network the task fails with
  the `curl` command that fetches the file by hand.
- About 11,000 rows per second on one thread (sandbox, 50,000 made-up pairs of about 30 characters
  a side; the model alone does about 28,000 lines per second). The cluster's CPUs ran
  `length_statistics` at about a third of the sandbox's speed, so expect a few thousand rows per
  second per task there: well under an hour for all rows with the yaml's 8 tasks. Not measured on
  the data.
- A change of the model settings makes the stored values stale (`--rerun-stale`). A change of the
  OpenCC tables does not: recompute by hand after replacing them.

## Report

`launch.sh report` adds four sections to the step's page:

- **Labels per dataset**: per side, the three most frequent labels of every dataset and their share.
- **Script of the target, and kana, per dataset**: rows with a Traditional, Simplified and
  undetermined target (what `include_traditional: false` removes is the first), sources without
  kana and targets with kana; a chart of the Traditional rows per dataset.
- **Label against characters**: per dataset, the rows where the two disagree (a source labelled
  Japanese without kana, a source with kana that is not labelled Japanese, a target labelled
  Mandarin with kana, a target of Han characters without kana that is not labelled Mandarin).
- **Label and its probability by line length**: per length band of each side, how many lines get
  the expected label (`jpn_Jpan` for the source, `cmn_Hani` for the target), and the
  probability's mean, median and 10 % to 90 % range; a chart per side. Needs `length_statistics`
  on the same rows.

What a filter removes per dataset is on the page itself: it opens with `jpn_cmn` set.

## Limits

- **Japanese against Chinese is the hard case on short lines.** Titles and names are often written
  with the same Han characters in both languages; neither the model nor a character count can tell
  such a line's language.
- **A short Chinese line often gets the label of another Chinese variety, or Japanese.** Of 20
  made-up Simplified Chinese words of two to four characters tried in the sandbox (2026-12-16),
  7 got `cmn_Hani`, 5 `wuu_Hani`, 2 `yue_Hani`, 1 `hak_Hani` and 5 `jpn_Jpan`, most with a
  probability above 0.9. Twenty made-up words show the effect, not its size: 11 % of the rows are
  titles, so read the "Label and its probability by line length" section before `jpn_cmn` is run
  on everything. `{column: target_label, in: [cmn_Hani, yue_Hani, wuu_Hani, hak_Hani, lzh_Hani]}`
  accepts every Chinese variety; summing their probabilities is in the plan's "Left for later".
- **`cmn_Hani` also takes in text of other Chinese varieties** (precision 0.67 on the authors' test
  split), so the label alone does not show that a target is Mandarin.
- **A Traditional line is not always labelled `cmn_Hani`.** Of nine made-up Traditional Mandarin
  sentences tried in the sandbox (2026-12-16), eight got `cmn_Hani` and one `yue_Hani` (Cantonese)
  with 0.91; their nine Simplified forms all got `cmn_Hani`. Nine made-up sentences show that it
  happens, not how often. So with `include_traditional: true`, `target_label equals cmn_Hani`
  still drops some Traditional rows; `{column: target_label, in: [cmn_Hani, yue_Hani]}` keeps them.
  The "Labels per dataset" table of the report shows how many rows each label has.
- **A line without letters gets a label anyway** (a line of digits got `kpv_Cyrl` with 0.995 in the
  sandbox). The non-letter share of `length_statistics` finds such lines.
- **Short lines of shared characters are `undetermined`** and are kept with either setting.
- **The script is as good as the tables.** OpenCC's tables list characters, not words; regional
  word choice is not looked at.
- **Text is never converted.** Traditional rows are kept or dropped, not rewritten.

## Tests

`python dataset_preprocessing/steps/language_id/test_step.py` (made-up lines, a made-up model).
The control with the real model runs when the model file is at its place under
`$HFMT_PREPROCESS_WORK_DIR` (after the step's first run; `source dataset_preprocessing/local_setting.sh`
first): made-up Japanese lines must get `jpn_Jpan`, Simplified Chinese ones `cmn_Hani`, and
Traditional ones the label of a Chinese variety. It passed in the sandbox on 2026-12-16.
