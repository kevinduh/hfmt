# `dataset_selection`

The first step of the pipeline: which datasets (corpora) are used at all. It stores the dataset of
every row, and its filter leaves whole datasets out by file id. No model and no text is looked at:
it runs in the shared CPU environment. Written on 2026-12-17; no test file yet, and not run on the
sample or the data.

## Column

| Column | Type | Meaning |
|---|---|---|
| `dataset` | label | the corpus of the row's raw file, as `files:` in the pipeline yaml names it |

A row's id already holds its file id. The column exists so that leaving datasets out is an ordinary
condition: recorded in `filter.yaml`, counted by `status`, and shown on the step's report page.

## Filters

A filter names the files to leave out by their `file_id` in the pipeline yaml:

```yaml
- name: dataset_selection
  type: dataset_selection
  input: all
  filters:
    selected:
      input: all
      exclude_file_ids: [15, 19, 20]    # php and the two title corpora
```

The pipeline yaml leaves out ten files (2026-12-17): the two title corpora (19, 20), the software
interface strings (13 to 18) and scripture (11, 12), 3,393,865 rows or 12.4 %. Its comment says why.

- `exclude_file_ids` becomes the condition "`dataset` is one of the others". A value that is not a
  `file_id` of the pipeline's `files` stops the filter with the value in the message, and so does a
  list that leaves out every dataset. An empty list keeps every row.
- `keep:` conditions work as in every step, so `{column: dataset, in: [...]}` with corpus names is
  the same filter written the other way round. The report page prints that form.
- Several filters can stand next to each other (`selected`, `without_titles`, ...), each a row list
  of its own.

## Where it sits

In the pipeline yaml the selection is the input of `deduplicate` and of its filter `strict`.
The other filters follow from `strict`, so everything after works on the selected datasets:

```
dataset_selection/selected -> deduplicate/strict -> length_statistics/basic -> length_statistics/strict
    -> language_id/jpn_cmn -> the model steps
```

Run the step and its filter before `deduplicate`:

```bash
bash $launch compute $pipeline dataset_selection
bash $launch filter  $pipeline dataset_selection selected
```

## Changing the selection

`deduplicate` counts a row's earlier copies among the selected rows, so a pair that also occurs in
a left-out dataset keeps its first copy among the datasets that stay. The counts therefore depend
on the selection:

1. Change `exclude_file_ids` and run the filter `selected` again.
2. Remove `steps/deduplicate` in the work folder and compute `deduplicate` again (its README has
   the commands). `compute deduplicate` stops and says so when this was forgotten.
3. Run the filters after it again, in order: `status` lists them as not up to date.

Columns of the other steps (lengths, language labels, model scores) are per row and stay valid. A
dataset that is added back has no model scores yet: `compute` of a model step fills them in.

## Report

The page comes from the declared column: the rows per dataset, with a filter's selection set when
the page opens on it. The step adds no sections of its own.

On this page the selection appears twice: as the page's dataset tick boxes, which change what is
looked at, and as the values of `dataset`, which are the filter. Only the second goes into the
`keep:` lines.

## Limits

- A dataset is a file of `files:`. A corpus split over several files is left out file by file.
- The condition lists the corpora that stay, worked out from `files:` when the filter runs. After
  a file is added to `files:`, run the filter again: the new file is then kept.
- On the page, a dataset without rows (the empty `Neulab-tedtalks_train-1`, or one the sample does
  not hold) is named next to the filter list as a value the page does not have.
