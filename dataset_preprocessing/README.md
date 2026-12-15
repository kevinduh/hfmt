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
