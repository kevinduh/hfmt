# `deduplicate`

Finds rows whose text equals an earlier row's, or a line of the dev or test set. Background:
`features/17_dataset_preprocessing/evidence.md` 3.2 and A5.

## Install

Nothing of its own. It runs in the CPU environment: `bash dataset_preprocessing/install.sh cpu`.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch compute $pipeline deduplicate            # after the filter dataset_selection/selected
bash $launch filter  $pipeline deduplicate strict
```

`compute` is one task: a row's count depends on all rows before it. The step cannot be launched
with `--rows`.

**After a change of the selected datasets, compute it again from nothing.** The counts belong to
the rows they were made among. `compute` stops before anything is submitted and says so. Then:

```bash
rm -r $HFMT_PREPROCESS_WORK_DIR/<pipeline name>/steps/deduplicate    # its columns and its filters' row lists
bash $launch compute $pipeline deduplicate
bash $launch filter  $pipeline deduplicate strict                    # then the filters after it, in order
```

## Columns

For each row, how many rows before it have the same text: the first row of a group of equal texts
has 0, the second 1, and so on. There is one count per comparison, nine in all, named
`<match>_<text>_earlier_copies` (for example `pair_exact_earlier_copies`).

| `<match>` | Rows are copies when |
|---|---|
| `pair` | source and target are both equal |
| `source` | the sources are equal, whatever the targets |
| `target` | the targets are equal, whatever the sources |

| `<text>` | What is compared |
|---|---|
| `exact` | the text as it is |
| `normalised` | Unicode NFKC, runs of whitespace as one space, none at the ends, case folded |
| `loose` | the normalised text with every digit as `0`, and without punctuation, symbols and whitespace |

| Column | Type | Meaning |
|---|---|---|
| `<match>_<text>_earlier_copies` | whole number | rows before this one with the same text |
| `equals_heldout_<text>` | true/false | the source equals a line of a held-out source file, or the target a line of a held-out target file |

- "Before" is the order of `files:` in the pipeline yaml.
- Copies are counted among the rows of the step's `input:` (`dataset_selection/selected`): a copy
  in a dataset that is left out does not count.
- The held-out files are the step's `heldout_files`: `[source file, target file]` pairs under
  `heldout_dir`. A change of them makes the stored values stale (`--rerun-stale`).

## Filters

Conditions on the columns. `at_most: 0` on a count keeps one row of every group; `at_most: 2`
keeps three. The pipeline yaml has one filter, `strict`:

```yaml
strict:
  input: dataset_selection/selected
  keep:
    - {column: pair_loose_earlier_copies, at_most: 0}
    - {column: source_loose_earlier_copies, at_most: 0}
    - {column: target_loose_earlier_copies, at_most: 0}
    - {column: equals_heldout_loose, equals: false}
```

- **A row stays only if both its sides are new**: no earlier row has the same source, and none the
  same target. Other translations of a sentence that came before are dropped.
- **It drops more than one row per group needs.** A count looks at all earlier rows, also at those
  the filter drops. With (S1, T1), (S1, T2), (S2, T2) in that order, the second row goes for its
  source and the third for its target, although T2 is in no row that stays.
- **What it cuts**, in total and per dataset, is on the step's report page, which opens with
  `strict` set. Move one control back to "any" to see what that condition alone cuts.

## Report page

`launch.sh report` adds one table: the exact pairs that datasets share.

## Limits

- **Run it before filters that treat copies differently.** A count of 1 says an earlier copy
  exists. If a later filter drops that earlier copy, both are gone. So `strict` comes first and the
  other filters read the rows it keeps.
- **The first copy is kept**, not the best one by a score.
- **`loose` merges rows that are not copies**: sentences that differ only in their digits, and
  rows of punctuation or symbols only.
- **Held-out lines are compared whole.** A training sentence inside a longer held-out paragraph is
  not found.
- **Numbers in kanji are not digits**, so `loose` leaves them as they are.

## Tests

`dataset_preprocessing/core/env/bin/python dataset_preprocessing/steps/deduplicate/test_step.py`
(made-up rows, counts worked out by hand).
