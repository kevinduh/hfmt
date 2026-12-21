# `length_statistics`

Lengths, the length ratio, empty and identical sides, and columns that find rows that are not
sentences. Background: `features/17_dataset_preprocessing/evidence.md` 3.1.

## Install

Nothing of its own. It runs in the CPU environment: `bash dataset_preprocessing/install.sh cpu`.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch compute $pipeline length_statistics
bash $launch filter  $pipeline length_statistics strict      # after the filter deduplicate/strict
```

## Columns

Lengths are counted in characters, on the text as it is.

| Column | Type | Meaning |
|---|---|---|
| `source_characters`, `target_characters` | whole number | characters in the side |
| `length_ratio` | number | source characters ÷ target characters. No value when a side is empty |
| `source_equals_target` | true/false | the two sides are the same string |
| `has_empty_side` | true/false | a side has no characters, or whitespace only |

The next columns are computed on a Unicode NFKC copy of each side, which turns full-width digits,
brackets and punctuation into the ordinary ones.

| Column | Type | Meaning |
|---|---|---|
| `source_non_letter_share`, `target_non_letter_share` | number, 0 to 1 | share of the side's characters, whitespace aside, that are not letters. Kana and Han characters are letters. No value for an empty side |
| `numbers_match` | true/false | the two sides hold the same numbers, in any order (`1,000` equals `1000`). Two sides without numbers match |
| `brackets_match` | true/false | the two sides hold the same number of bracket characters `()[]{}【】〔〕` |
| `source_longest_repeated_run`, `target_longest_repeated_run` | whole number | the longest run of one character repeated |

## Filters

Conditions on the columns. The pipeline yaml has two, both on the rows `deduplicate/strict` keeps:

- `basic`: no empty side, and the two sides differ. No other filter reads it.
- `strict`: the same two conditions and the ones below. `language_id/jpn_cmn` reads it.

| Condition of `strict` | Where the value comes from |
|---|---|
| source at least 10 characters, target at least 8 | about 5 tokens, the minimum in several WMT systems (`evidence.md` 3.1) |
| the upper length limits and the `length_ratio` range | set on the step's report page |
| both non-letter shares at most 0.5 | published practice (`evidence.md` 3.1). Digits are not letters, so rows of dates and figures go too |
| `numbers_match` and `brackets_match` true | wrong for numbers written in kanji, which this filter accepts losing |
| both longest repeated runs at most 6 | a double ellipsis is a run of 6 after NFKC |

A relative rule is written with fractions, measured on the filter's input rows:

```yaml
not_longest:
  input: length_statistics/basic
  keep:
    - {column: source_characters, drop_top_fraction: 0.01}    # drop the 1 % longest sources
    - {column: length_ratio, drop_bottom_fraction: 0.005}     # and the most lopsided pairs
```

On the report page each slider shows the share of the rows it cuts, which is the fraction to
write. A row without a ratio fails any condition on `length_ratio`.

## Limits

- **Thresholds from papers do not transfer**: they were set on Latin-script data. Set ours on the
  report page.
- **Numbers in kanji are not parsed.** `3人` against `三人` is a mismatch, so `numbers_match: false`
  is a hint, not proof.
- **A decimal point is treated as a separator**: `3.5` and `35` give the same digits.
- **Corner brackets `「」『』` and `《》` are not counted**: they are quotation and title marks.
- **NFKC can add brackets**: a character such as `㈱` becomes `(株)`.
- **A side of invisible characters only** (a zero-width space) is not an empty side; its non-letter
  share is 1.

## Tests

`dataset_preprocessing/core/env/bin/python dataset_preprocessing/steps/length_statistics/test_step.py`
(made-up lines, hand-computed values for every column).
