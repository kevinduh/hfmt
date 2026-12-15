# `deduplicate`

Finds rows whose text is equal and keeps some rows of each group. No model: it runs in the shared
CPU environment. Background: `features/17_dataset_preprocessing/evidence.md` 3.2 and A5.

## Columns

Pass 1 stores nine 64-bit hashes per row: `pair_`, `source_` and `target_`, each as `exact`,
`normalised` and `loose` (`pair_exact`, `source_loose`, ...). They are kept out of the report's
charts: a hash has no distribution worth showing.

| Text level | What is compared |
|---|---|
| `exact` | the text as it is |
| `normalised` | Unicode NFKC, every run of whitespace as one space and none at the ends, case folded |
| `loose` | the normalised text with every digit replaced by `0`, and punctuation, symbols, control characters and whitespace removed |

- The pair is hashed as the source, a line break, the target, each at the same level.
- The hash is the first 8 bytes of BLAKE2b over the UTF-8 text, so it is the same on every machine.

## Filters

The step has its own filter. It groups its input rows by one hash and keeps some rows of each group.

| Parameter | Values | Meaning |
|---|---|---|
| `match` | `pair` (default), `source`, `target` | which text must be equal |
| `text` | `exact` (default), `normalised`, `loose` | how the text is compared |
| `keep_per_group` | 1 (default), N | rows kept per group |
| `rank_by` | none (default), `<step>.<column>` | which rows of a group are kept: the highest values of this column. Without it: the rows that come first in the data (the order of `files:` in the pipeline yaml) |
| `exclude_heldout` | list of `[source file, target file]` | also drops rows whose source or target equals a line of these files, which are under `heldout_dir` |
| `missing` | `stop` (default), `drop` | what a row without a hash or without a `rank_by` value does |

The pipeline yaml has one filter, `exact_pair`: one row of every exact pair, and no row that equals a
line of the dev or test set.

```yaml
exact_pair:
  input: all
  match: pair
  text: exact
  keep_per_group: 1
  exclude_heldout:
    - [wmt24pp/wmt24pp.ja, wmt24pp/wmt24pp.zh]
    - [wmt_devsets/txt/wmttest2024.ja-zh.ja, wmt_devsets/txt/wmttest2024.ja-zh.zh]
```

One-sided de-duplication by score, at most the three best-scored translations of each source:

```yaml
best_three_per_source:
  input: [deduplicate/exact_pair, cometkiwi22/upper_half]
  match: source
  keep_per_group: 3
  rank_by: cometkiwi22.score
```

- Rows that equal a held-out line are dropped first, so they never take another row's place in a group.
- With `rank_by`, rows with the same score stay in the order of the data; a score that is not a number ranks last.
- A filter of this step takes no `keep:` conditions. Put them into a filter of the column's own step and name it in `input`.
- `filter.yaml` records the groups, the largest group, the rows beyond `keep_per_group` and the rows that equal a held-out line.

## Report

`launch.sh report` adds to the step's page: the rows with equal text for every `match` and `text`,
the groups by size, the rows that repeat an earlier row per dataset, the exact pairs that datasets
share, the rows that equal a held-out line per dataset (at all three text levels), and the largest
`loose` groups with a few rows of each. The page has no sliders: the step has no column to chart.

## Limits

- **`loose` can merge rows that are not copies**: rows that differ only in their digits, and rows of
  punctuation or numbers only. Read its largest groups in the report before using it.
- **`exclude_heldout` finds whole lines only**, as exact text. A training sentence inside a longer
  held-out paragraph is not found.
- **Numbers in kanji are not digits**, so `loose` leaves them as they are.
- **Which copy survives depends on the order of the data** unless `rank_by` is set, so the rows a
  dataset loses depend on where its file is in `files:`.
