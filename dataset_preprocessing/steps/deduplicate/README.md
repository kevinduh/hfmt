# `deduplicate`

Finds rows whose text equals an earlier row's, or a line of the dev or test set. No model: it runs in
the shared CPU environment. Background: `features/17_dataset_preprocessing/evidence.md` 3.2 and A5.

## Columns

For each row, how many rows before it have the same text. The first row of a group of equal texts
has 0, the second 1, and so on. There is one column per comparison, nine in all:
`<match>_<text>_earlier_copies`, for example `pair_exact_earlier_copies`.

| `<match>` | Rows are copies when |
|---|---|
| `pair` | source and target are both equal |
| `source` | the sources are equal, whatever the targets |
| `target` | the targets are equal, whatever the sources |

| `<text>` | What is compared |
|---|---|
| `exact` | the text as it is |
| `normalised` | Unicode NFKC, every run of whitespace as one space and none at the ends, case folded |
| `loose` | the normalised text with every digit replaced by `0`, and punctuation, symbols, control characters and whitespace removed |

| Column | Type | Meaning |
|---|---|---|
| `<match>_<text>_earlier_copies` | whole number | rows before this one with the same text |
| `equals_heldout_exact`, `equals_heldout_normalised`, `equals_heldout_loose` | true/false | the source equals a line of a held-out source file, or the target a line of a held-out target file |
| `<match>_<text>` | 64-bit hash | what the counts were made from; not shown in the report |

- "Before" is the order of the data: the order of `files:` in the pipeline yaml.
- Copies are counted among all ingested rows, whatever rows the step is asked for.
- The held-out files are the step's `heldout_files`: `[source file, target file]` pairs under `heldout_dir`.
- The hash is the first 8 bytes of BLAKE2b over the UTF-8 text; a pair is the source, a line break, the target.

## Filters

The filters are the default ones: conditions on columns. Keeping one row of every group is
`at_most: 0` on a count; keeping three is `at_most: 2`. The pipeline yaml has one, `exact_pair`:

```yaml
exact_pair:
  input: all
  keep:
    - {column: pair_exact_earlier_copies, at_most: 0}
    - {column: equals_heldout_exact, equals: false}
```

The step's report page has a control per comparison and opens with `exact_pair` set. Moving
another one (say `pair_loose_earlier_copies` to at most 0) shows what it would cut, per dataset and
row by row; "rows that only the column of the chart cuts" lists what it removes beyond the
conditions already set.

## Running it

`launch.sh compute <yaml> deduplicate` is one task: it reads every shard once, since a row's count
depends on all rows before it. A change of `heldout_files` makes the stored values stale
(`--rerun-stale`).

## Report

`launch.sh report` adds one table to the page: the exact pairs that datasets share.

## Limits

- **Use it on all rows, before filters that treat copies differently.** A count of 1 says an earlier
  copy exists somewhere in the data. If another filter drops that earlier copy, both are gone. For
  exact pairs this cannot happen with filters on the text alone, since copies get the same values.
- **The best copy by a score is not chosen**: the first one in the data is kept.
- **`loose` can merge rows that are not copies**: rows that differ only in their digits, and rows of
  punctuation or numbers only.
- **Held-out lines are compared whole.** A training sentence inside a longer held-out paragraph is
  not found.
- **Numbers in kanji are not digits**, so `loose` leaves them as they are.
