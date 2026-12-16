# Dataset preprocessing

Scores and filters bitext for training (feature `17_dataset_preprocessing`). A pipeline yaml
(`conf/wmt25_jpn-zho.yaml`) names the raw files, the steps and their filters. Each step computes
columns once per row (pass 1). A filter then turns those columns into a row list of kept rows
(pass 2). Design and decisions: `features/17_dataset_preprocessing/plan.md`.

The data is proprietary: nothing here goes to W&B, and the work folder stays out of version control.

## Setup (once per machine)

```bash
bash dataset_preprocessing/install.sh cpu        # needs conda on PATH; creates core/env/
cp dataset_preprocessing/local_setting.sh.example dataset_preprocessing/local_setting.sh
# then set the raw, work and held-out folders in local_setting.sh
```

GPU steps get their own environment: `install.sh <comet_quality|laser_similarity|labse_similarity>`.

## Running a pipeline (cluster login node)

Every command is `bash dataset_preprocessing/launch.sh <command> <pipeline yaml> [...]`.

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch ingest  $pipeline                              # raw files -> shards (once)
bash $launch compute $pipeline length_statistics            # pass 1 of one step (sbatch array)
bash $launch filter  $pipeline length_statistics basic      # pass 2: the row list of a filter
bash $launch report  $pipeline                              # statistics.json and the steps' own sections
bash $launch status  $pipeline                              # done / stale / failed / pending per step
bash $launch serve   $pipeline                              # the report pages; on your machine, see below
```

- **Order.** Launch one step at a time, by name. Run `compute` again to resume: shards that are done are skipped.
- **`compute` options.** `--rows <row list>` (`all`, `<step>/<filter>`, `subsets/<name>`) replaces the step's input. `--gres gpu:<type>:1` overrides the GPU type. `--rerun-stale` recomputes shards made by another checkpoint.
- **Flags.**
  - `SAMPLE=1`: work on the small sample.
  - `DRYRUN=1`: print the sbatch command only.
  - `LIMIT_SHARDS=1`: a pilot shard.
  - `LOCAL=1`: run without Slurm.
- **Output.** Everything goes under `$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/`. Logs are in `logs/` and `steps/<step>/logs/`.
- **Where they run.** Every command but `status` and `serve` is a Slurm job; `status` runs on the login node. `serve` is not a job: it runs where you look at the reports.
- **Not built yet.** `subset`.

## Steps

Each step has a folder under `steps/` with a `README.md`: its columns, settings, filters, what its
report adds and its limits. The pipeline yaml names them in the order they are meant to start.

| Step in the yaml | Folder | Runs on | What it stores per row |
|---|---|---|---|
| `deduplicate` | `steps/deduplicate` | CPU | earlier rows with the same pair, source or target; whether a side equals a held-out line |
| `length_statistics` | `steps/length_statistics` | CPU | lengths in characters, the ratio, empty and identical sides, junk-rule columns |
| `language_id` | `steps/language_id` | CPU | GlotLID's label and probability, kana and Han counts per side; the script of the target |
| `cometkiwi22`, `cometkiwi23_xl`, `xcomet_xl`, `xcomet_xxl` | `steps/comet_quality` | GPU, own environment | a COMET quality score; the pair's length in the model's tokens and whether it was cut |
| `labse_similarity` | `steps/labse_similarity` | GPU, own environment | cosine similarity of the two sides' LaBSE embeddings; whether a side was cut |
| `laser_similarity` | `steps/laser_similarity` | GPU, own environment | cosine similarity of the two sides' LASER embeddings |

- **The CPU steps' filters are chained**: `deduplicate/exact_pair` reads all rows,
  `length_statistics/basic` reads what it keeps, and `language_id/jpn_cmn` reads what `basic`
  keeps. Run the filters in that order. The model steps take `language_id/jpn_cmn` as their input.
- **A model step starts with its environment and a pilot shard**:
  `bash dataset_preprocessing/install.sh comet_quality`, then
  `LIMIT_SHARDS=1 bash $launch compute $pipeline cometkiwi22`. The first task downloads the
  checkpoint. The COMET checkpoints are gated: their README says how to give jobs a token.
- **The three model steps have not run anywhere yet.** Each README lists what to check after the
  install, and each `test_step.py` holds a control with made-up sentences for the cluster.

## Looking at the reports (your machine)

The server reads a pipeline's work folder at `$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/`, the same layout as on the cluster. Copy that folder to the same place under a local folder of your choice. Then point the local `local_setting.sh` at it:

```bash
# on your machine; <local work dir> is any folder outside version control, e.g. dataset_preprocessing_output/wmt
rsync -avzhP --exclude='*.tmp-*' \
    <user>@<login host>:<cluster work dir>/ <local work dir>/
```

```bash
# dataset_preprocessing/local_setting.sh on your machine
export HFMT_PREPROCESS_WORK_DIR=<local work dir>      # holds wmt25_jpn-zho/ (shards/, steps/, report/, ...)
export HFMT_PREPROCESS_RAW_DIR=/unused                # must be set; serve does not read the raw files
export HFMT_PREPROCESS_HELDOUT_DIR=/unused            # must be set; serve does not read the held-out files
```

- **What to copy.** Copy all of the work folder, including the shard text (`shards/shard-*.jpn|zho`, 4.4 GB), which the pages need to show rows. Without the text, the pages still show every number.
- **Keep it private.** The folder is the data itself: keep it out of version control and off shared drives.
- **Updating.** Running the same rsync again copies only what changed.

Then start the server:

```bash
bash dataset_preprocessing/launch.sh serve dataset_preprocessing/conf/wmt25_jpn-zho.yaml
# open http://127.0.0.1:8000/   (Ctrl-C stops it; --port <n> for another port)
```

The index lists the steps, and each step has its own page:

- **Controls.** A slider or choice per column, the datasets to include, and the step's configured filters already set.
- **Charts.** They show what the other conditions keep and zoom to it; outliers go into a bar at each end. Hover over a bar to see rows from it.
- **Rows and settings.** A table of the rows that are cut (click a heading to sort, page through all of them), and the settings as `keep:` lines to paste into the yaml.

Every number is counted on all rows. A step's page takes a few seconds to load the first time, about 6 s for 27M rows.

The server answers this machine only. Use `--host 0.0.0.0` only inside a container whose port you publish.

## Tests

```bash
for t in dataset_preprocessing/core/test_*.py dataset_preprocessing/steps/*/test_*.py dataset_preprocessing/tools/test_*.py; do
    dataset_preprocessing/core/env/bin/python $t | tail -1
done
```

They use made-up sentences only. The page tests need `node` and skip themselves without it.

The steps with a model are tested with a made-up model in its place. Each also has a control with
the real model, which says "skipped" where the model is not available:

- `language_id`: after its first run (the model file is then under `$HFMT_PREPROCESS_WORK_DIR`),
  `source dataset_preprocessing/local_setting.sh` and run its `test_step.py` in the CPU environment.
- `comet_quality`, `labse_similarity`, `laser_similarity`: run `test_step.py` with the step's own
  environment, e.g. `dataset_preprocessing/steps/comet_quality/env/bin/python dataset_preprocessing/steps/comet_quality/test_step.py`, on a GPU node.
