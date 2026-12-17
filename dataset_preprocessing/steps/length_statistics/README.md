# `length_statistics`

Lengths, the length ratio, empty and identical sides, and junk-rule columns. No model: it runs in the
shared CPU environment, at about 70,000 rows per second per task (measured on the 0.1 % sample in the
sandbox). Background: `features/17_dataset_preprocessing/evidence.md` 3.1.

## Columns

Lengths are counted in characters, on the text as it is.

| Column | Type | Meaning |
|---|---|---|
| `source_characters`, `target_characters` | whole number | characters in the side |
| `length_ratio` | number | source characters ÷ target characters. No value when a side is empty |
| `source_equals_target` | true/false | the two sides are the same string |
| `has_empty_side` | true/false | a side has no characters, or whitespace only |

The junk-rule columns find rows that are not sentences. They are computed on a Unicode NFKC copy of
each side, which turns full-width digits, brackets and punctuation into the ordinary ones.

| Column | Type | Meaning |
|---|---|---|
| `source_non_letter_share`, `target_non_letter_share` | number, 0 to 1 | share of the side's characters, whitespace aside, that are not letters. Kana and Han characters are letters. No value for an empty side |
| `numbers_match` | true/false | the two sides hold the same numbers, in any order. A separator between digits is removed first, so `1,000` equals `1000`. Two sides without numbers match |
| `brackets_match` | true/false | the two sides hold the same number of bracket characters `()[]{}【】〔〕`, of any kind |
| `source_longest_repeated_run`, `target_longest_repeated_run` | whole number | the longest run of one character repeated |

## Filters

The filters are the default ones: conditions on columns (`equals`, `in`, `at_least`, `at_most`,
`drop_top_fraction`, `drop_bottom_fraction`, `keep_top_rows`, `keep_bottom_rows`). The pipeline yaml
has one, `basic`, which drops only rows that are wrong whatever the use. Its input is the rows that
`deduplicate/strict` keeps, so that filter is run first:

```yaml
basic:
  input: deduplicate/strict
  keep:
    - {column: has_empty_side, equals: false}
    - {column: source_equals_target, equals: false}
```

A second one, `strict`, reads what `basic` keeps (added on 2026-12-17). It puts precision first,
for a training set of under a million rows: when 1 row in 27 is kept, a rule that also drops good
rows costs nothing. Its values are starting values to try on the step's report page, not measured
choices:

| Condition | Where the value comes from | Rows it drops, of all 27.4M (2026-12-10) |
|---|---|---|
| source at least 10 characters, target at least 8 | about 5 tokens, the minimum in several WMT systems (`evidence.md` 3.1); the character counts are Claude's approximation | not counted |
| both sides at most 1,000 characters | longer than any quality model reads | 1,208 |
| `length_ratio` from 0.33 to 3.75 | the 1st and the 99th percentile of all rows | 545,187 |
| both non-letter shares at most 0.5 | published practice (`evidence.md` 3.1). Digits are not letters, so rows of dates and figures go too | about 1,084,000 |
| `numbers_match` and `brackets_match` true | wrong for numbers written in kanji, which this filter accepts losing | 4,010,020 and 2,038,811 |
| both longest repeated runs at most 6 | a double ellipsis is a run of 6 after NFKC; 7 and more is junk | 25,451 |

The counts overlap, and they were made before any dataset was left out. `language_id/jpn_cmn` reads
`length_statistics/strict`.

Further limits are added as filters of their own once the report page shows the distributions
(it opens with the configured filters set, and its sliders show what any threshold would cut, with
the rows). A relative rule for outliers, measured on the rows `basic` keeps:

```yaml
not_longest:
  input: length_statistics/basic
  keep:
    - {column: source_characters, drop_top_fraction: 0.01}    # drop the 1 % longest sources
    - {column: length_ratio, drop_top_fraction: 0.005}        # and the most lopsided pairs,
    - {column: length_ratio, drop_bottom_fraction: 0.005}     # on both ends
```

Each relative condition is resolved on the filter's input rows. In the report page, each slider
shows what share of the rows it cuts at each end, which is the fraction to write; `statistics.json`
lists what the usual fractions resolve to. A row without a ratio fails any condition on
`length_ratio`.

## Limits

- **Thresholds from papers do not transfer.** "Over 50 % non-alphabetic" and "under 70 % alphabetic"
  were set on Latin-script data. Set ours from the report.
- **Numbers in kanji are not parsed**, since the same characters are ordinary words. `3人` against
  `三人` is a mismatch, so `numbers_match: false` is a hint, not proof.
- **A decimal point is treated as a separator**: `3.5` and `35` give the same digits.
- **Corner brackets `「」『』` and `《》` are not counted**: they are quotation and title marks.
- **NFKC can add brackets**: a character such as `㈱` becomes `(株)`.
- **A side of invisible characters only** (a zero-width space) is not an empty side; its non-letter
  share is 1.

## Tests

`python dataset_preprocessing/steps/length_statistics/test_step.py` (made-up lines, hand-computed
values for every column).
