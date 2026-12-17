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
- Copies are counted among the rows of the step's `input:`. In the pipeline yaml that is
  `dataset_selection/selected`: a copy in a dataset that is left out does not count.
- The held-out files are the step's `heldout_files`: `[source file, target file]` pairs under `heldout_dir`.
- The hash is the first 8 bytes of BLAKE2b over the UTF-8 text; a pair is the source, a line break, the target.

## Filters

The filters are the default ones: conditions on columns. Keeping one row of every group is
`at_most: 0` on a count; keeping three is `at_most: 2`. The pipeline yaml has one, `strict`, the
strictest the columns allow (chosen on 2026-12-17; until then `exact_pair`: one row of every exact
pair, and no exact held-out line):

```yaml
strict:
  input: dataset_selection/selected
  keep:
    - {column: pair_loose_earlier_copies, at_most: 0}
    - {column: source_loose_earlier_copies, at_most: 0}
    - {column: target_loose_earlier_copies, at_most: 0}
    - {column: equals_heldout_loose, equals: false}
```

- **It is the strictest combination.** Texts that are equal as they are, are equal as normalised
  and as loose text, so a loose count is never below the exact or the normalised one. A copy of
  the pair is a copy of the source and of the target, so the first line follows from the next two;
  it is there so that the page shows it set.
- **A row stays only if both its sides are new**: no earlier row of the input has the same source,
  and none has the same target. Other translations of a sentence that came before are dropped.
- **It drops more than one row per group needs.** A count looks at all earlier rows of the input,
  also at those the filter drops. With (S1, T1), (S1, T2), (S2, T2) in that order, the second row
  goes for its source and the third for its target, although T2 is in no row that stays.
- **`loose` merges rows that are not copies**: sentences that differ only in their digits, and
  rows of punctuation or symbols only (one row of all of them stays).
- **What it costs is not measured.** On all rows (sandbox, 2026-12-15, hashes only) the source as
  exact text alone removed 22.3 % and the target alone 18.6 %; the loose pair removed 9.5 %. Both
  sides as loose text remove more than either. The step's page opens with `strict` set and gives
  the count in total and per dataset.

The step's report page has a control per comparison. Moving one (say `source_loose_earlier_copies`
back to any) shows what that condition alone cuts, per dataset and row by row; "rows that only the
column of the chart cuts" lists what it removes beyond the conditions already set.

## Running it

`launch.sh compute <yaml> deduplicate` is one task: it reads every shard of its input once, since a
row's count depends on all rows before it. A change of `heldout_files` makes the stored values
stale (`--rerun-stale`).

**After a change of the input's rows, the step is computed from nothing.** Every count belongs to
the row list it was made among, which `steps/deduplicate/counted_rows.json` in the work folder
names. When the input holds other rows now (`exclude_file_ids` of `dataset_selection/selected` was
changed and that filter run again), `compute` stops before anything is submitted and says so. Then:

```bash
rm -r $HFMT_PREPROCESS_WORK_DIR/<pipeline name>/steps/deduplicate    # its columns and its filters' row lists
bash $launch compute $pipeline deduplicate
bash $launch filter  $pipeline deduplicate strict                    # then the filters after it, in order
```

Values stored before 2026-12-17 were counted among all ingested rows. They stay valid as long as
the input holds every row (`exclude_file_ids: []`). The step cannot be launched with `--rows`.

## Report

`launch.sh report` adds one table to the page: the exact pairs that datasets share.

## Limits

- **Use it before filters that treat copies differently.** A count of 1 says an earlier copy
  exists among the step's input rows. If a later filter drops that earlier copy, both are gone. For
  exact pairs this cannot happen with filters on the text alone, since copies get the same values.
  For one-sided and loose copies it can, so `strict` is followed by filters on the rows it keeps.
  Leaving out a dataset is such a filter, which is why the selection of datasets is the step's input.
- **The best copy by a score is not chosen**: the first one in the data is kept.
- **`loose` can merge rows that are not copies**: rows that differ only in their digits, and rows of
  punctuation or numbers only.
- **Held-out lines are compared whole.** A training sentence inside a longer held-out paragraph is
  not found.
- **Numbers in kanji are not digits**, so `loose` leaves them as they are.
