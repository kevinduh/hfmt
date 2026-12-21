# `dataset_selection`

Which datasets (corpora) are used at all. The step stores the dataset of every row, and its filter
leaves whole datasets out. It is the first step of the pipeline: everything after it works on the
datasets that stay.

## Install

Nothing of its own. It runs in the CPU environment: `bash dataset_preprocessing/install.sh cpu`.

## Use

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch compute $pipeline dataset_selection
bash $launch filter  $pipeline dataset_selection selected
```

Run both before `deduplicate`, which reads `dataset_selection/selected`.

## Column

| Column | Type | Meaning |
|---|---|---|
| `dataset` | label | the corpus of the row's raw file, as `files:` in the pipeline yaml names it |

## Filter

A filter names the files to leave out by their `file_id` in the pipeline yaml:

```yaml
- name: dataset_selection
  type: dataset_selection
  input: all
  filters:
    selected:
      input: all
      exclude_file_ids: [13, 14, 15, 16, 17, 18, 19, 20]
```

- A value that is not a `file_id` of `files:` stops the filter, and so does a list that leaves out
  every dataset. An empty list keeps every row.
- `keep:` conditions work too: `{column: dataset, in: [...]}` with corpus names is the same filter
  written the other way round. The report page prints that form.

## Changing the selection

`deduplicate` counts copies among the selected rows, so its counts depend on the selection:

1. Change `exclude_file_ids` and run the filter `selected` again.
2. Compute `deduplicate` again from nothing (its README has the commands). `compute deduplicate`
   stops and says so when this was forgotten.
3. Run the filters after it again, in order: `status` lists them as out of date.

The other steps' columns are per row and stay valid. A dataset that is added back has no model
scores yet: `compute` of a model step fills them in.

## Report page

The rows per dataset. The selection appears twice on this page: as the page's dataset tick boxes,
which change what is looked at, and as the values of `dataset`, which are the filter. Only the
second goes into the `keep:` lines.

## Limits

- A dataset is one file of `files:`. A corpus split over several files is left out file by file.
- After a file is added to `files:`, run the filter again: the new file is then kept.

## Tests

`dataset_preprocessing/core/env/bin/python dataset_preprocessing/steps/dataset_selection/test_step.py`
(made-up rows in several datasets).
