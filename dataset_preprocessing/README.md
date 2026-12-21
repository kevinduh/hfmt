# Dataset preprocessing

Scores and filters bitext, then writes the rows that are kept as training files.

1. A **step** computes columns for every row, once: lengths, language, quality scores.
2. A **filter** keeps the rows that pass conditions on those columns. What it keeps is a **row list**.
3. An **export** writes a row list as the two text files that training reads.

A pipeline yaml (`conf/wmt25_jpn-zho.yaml`) names the raw files, the steps and their filters.
The design is in `features/17_dataset_preprocessing/plan.md`.

The data is proprietary: nothing here goes to W&B, and the work folder stays out of version control.

## Install (once per machine)

```bash
bash dataset_preprocessing/install.sh cpu        # needs conda; creates core/env/
cp dataset_preprocessing/local_setting.sh.example dataset_preprocessing/local_setting.sh
```

Then set the three folders in `local_setting.sh`: the raw data, the work folder (everything is
written there) and the held-out sets.

Each model step has its own environment. Install the ones you will run:

```bash
bash dataset_preprocessing/install.sh comet_quality      # also: labse_similarity, laser_similarity
```

Check a new environment before launching anything with it:

```bash
env=dataset_preprocessing/steps/comet_quality/env
PYTHONNOUSERSITE=1 $env/bin/python -c "import dataset_preprocessing.core.worker" && echo "imports"
# on a GPU node: the step's tests, with the real model on made-up sentences
srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
    $env/bin/python dataset_preprocessing/steps/comet_quality/test_step.py
```

A good run ends with `N passed` and has no `skipped:` line (a skip means the real model was not used).

## Download the models (once per cluster, on the login node)

A compute node may not be allowed to download, so fetch the models first. `hf` comes with the
`hfmt` and `comet_quality` environments.

```bash
source dataset_preprocessing/local_setting.sh      # for HFMT_PREPROCESS_WORK_DIR, HF_HOME, HF_TOKEN

# language_id: GlotLID (781 MB), into the work folder, where the step looks for it
revision=4f3ae7047429cd39a273cd98a64e96b26a3402d7
hf download cis-lmu/glotlid model_v4.bin --revision $revision \
    --local-dir $HFMT_PREPROCESS_WORK_DIR/models/cis-lmu--glotlid/$revision

# cometkiwi22: the checkpoint (2.3 GB), and its encoder's config and tokenizer
hf download Unbabel/wmt22-cometkiwi-da
hf download microsoft/infoxlm-large --exclude "pytorch_model.bin"

# labse_similarity: the safetensors weights only (1.9 GB)
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/LaBSE', \
    ignore_patterns=['*.h5', '*.msgpack', '*.onnx', '*pytorch_model.bin'])"

# laser_similarity: not on the hub; loading it once fetches its files into ~/.cache/laser_encoders
dataset_preprocessing/steps/laser_similarity/env/bin/python -c \
    "from laser_encoders import LaserEncoderPipeline; LaserEncoderPipeline(laser='laser2')"
```

The larger COMET checkpoints, for the steps that use them:

| Step | Checkpoint | Size | Its encoder (config and tokenizer only) |
|---|---|---|---|
| `cometkiwi23_xl` | `Unbabel/wmt23-cometkiwi-da-xl` | 14.0 GB | `facebook/xlm-roberta-xl` |
| `xcomet_xl` | `Unbabel/XCOMET-XL` | 13.9 GB | `facebook/xlm-roberta-xl` |
| `xcomet_xxl` | `Unbabel/XCOMET-XXL` | 42.9 GB | `facebook/xlm-roberta-xxl` |

```bash
hf download Unbabel/XCOMET-XXL
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/xlm-roberta-xxl', \
    ignore_patterns=['*.bin', '*.safetensors'])"
```

- **The COMET checkpoints are gated.** Accept their licences on the Hugging Face account, then
  `hf auth login`, or `export HF_TOKEN=...` in `local_setting.sh`.
- **Check the quota of the cache's folder**, or move the cache with `HF_HOME` in `local_setting.sh`.
- **If a job still asks the hub with the files in place**, `export HF_HUB_OFFLINE=1` in `local_setting.sh`.

## Use (cluster login node)

Every command is `bash dataset_preprocessing/launch.sh <command> <pipeline yaml> [...]`.

```bash
launch=dataset_preprocessing/launch.sh
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml

bash $launch ingest  $pipeline                                  # 1. raw files -> shards (once)
bash $launch compute $pipeline dataset_selection                # 2. a step: its columns for every row
bash $launch filter  $pipeline dataset_selection selected       # 3. a filter of that step: its row list
bash $launch status  $pipeline                                  #    what is done, pending, failed, out of date
bash $launch report  $pipeline                                  # 4. the numbers behind the report pages
bash $launch export  $pipeline xcomet_xxl/roughly_one_million   # 5. training files from a row list
```

- **One step at a time, in the yaml's order.** Wait for a step's jobs to end (`status`) before the
  next command. `compute` again resumes: shards that are done are skipped.
- **The filters are chained**: each reads the rows the one before it keeps, so run them in order.
  `status` says which are out of date after a change.
- **A model step starts with a pilot shard**: `LIMIT_SHARDS=1 bash $launch compute $pipeline cometkiwi22`,
  then the same command without the flag.
- **Where they run.** `compute` is a Slurm job array and `ingest`, `filter`, `report` and `export`
  are one job each; `status` runs on the login node.
- **Output** goes under `$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/`; logs are in `logs/` and
  `steps/<step>/logs/`.

| Option or flag | Meaning |
|---|---|
| `compute ... --rows <row list>` | in place of the step's input: `all` or `<step>/<filter>`; several with commas mean the rows in every one. `report` takes it too |
| `compute ... --gres gpu:<type>:1` | another GPU type for this launch (`tools/gpu_free.sh` shows what is free) |
| `compute ... --rerun-stale` | recompute shards made by another checkpoint or precision |
| `SAMPLE=1` | work on the small sample, which has its own work folder |
| `DRYRUN=1` | print the sbatch command; write and submit nothing |
| `LIMIT_SHARDS=<n>` | compute only the first n pending shards |
| `LOCAL=1` | run here, without Slurm; `LOCAL_WORKERS=<n>` runs a compute in n processes |

A wrong command line prints this summary.

## Steps

Each step has a folder under `steps/` with a `README.md`: how to install and use it, its columns,
its filters and its limits.

| Step in the yaml | Folder | Runs on | What it stores per row |
|---|---|---|---|
| `dataset_selection` | `steps/dataset_selection` | CPU | the row's dataset, so a filter can leave datasets out |
| `deduplicate` | `steps/deduplicate` | CPU | earlier rows with the same text; whether a side is a held-out line |
| `length_statistics` | `steps/length_statistics` | CPU | lengths, the length ratio, junk-rule columns |
| `language_id` | `steps/language_id` | CPU | the language of each side; the script of the target |
| `cometkiwi22`, `cometkiwi23_xl`, `xcomet_xl`, `xcomet_xxl` | `steps/comet_quality` | GPU | a COMET quality score |
| `labse_similarity` | `steps/labse_similarity` | GPU | cosine similarity of the two sides' LaBSE embeddings |
| `laser_similarity` | `steps/laser_similarity` | GPU | cosine similarity of the two sides' LASER embeddings |

The model steps' `input` is `all`: with every row scored, a change of the CPU steps' filters needs no
new scores. `compute ... --rows language_id/jpn_cmn` scores only the rows that filter keeps.

## Filters

A filter is an entry under a step's `filters:` in the pipeline yaml:

```yaml
  - name: xcomet_xxl
    ...
    filters:
      roughly_one_hundred_thousand:
        input: language_id/jpn_cmn                               # the rows it reads: a row list, or `all`
        keep:
          - {column: score, at_least: 0.9}                       # a column of this step
          - {column: cometkiwi22.score, at_least: 0.8578}        # a column of another step: <step>.<column>
```

- **Conditions**: `at_least`, `at_most`, `equals`, `in`; and, measured on the filter's input rows,
  `drop_top_fraction`, `drop_bottom_fraction`, `keep_top_rows`, `keep_bottom_rows`. A row must pass all.
- **A row without a value** in a column stops the filter; `missing: drop` drops such rows instead.
- **Choose thresholds on the report pages** (below): they write the `keep:` lines to paste here.

## Training files (`export`)

```bash
bash $launch export $pipeline xcomet_xxl/roughly_one_million
```

writes into `<work folder>/exports/xcomet_xxl.roughly_one_million/`:

| File | Content |
|---|---|
| `xcomet_xxl.roughly_one_million.jpn` | the source of every row of the row list, one row per line |
| `xcomet_xxl.roughly_one_million.zho` | the target of the same rows, in the same order |
| `export.yaml` | the row list, the rows per dataset, a checksum of each file |

- **The text is unchanged.** The export has no settings: another training set is another filter.
- **It is refused while a filter in the chain is out of date**; the message lists the filters to
  run again, in order. `status` lists the exports and says when one is older than its row list.
- **A row with a carriage return in its text stops the export**, with the row's id: training's
  reader would split the line there. Leave the row out with a filter.

To train on it, list the two files in the experiment folder's `dataset.yaml`:

```yaml
# @package data
train:
  src:
    - /path/to/work/wmt25_jpn-zho/exports/xcomet_xxl.roughly_one_million/xcomet_xxl.roughly_one_million.jpn
  trg:
    - /path/to/work/wmt25_jpn-zho/exports/xcomet_xxl.roughly_one_million/xcomet_xxl.roughly_one_million.zho
```

## Report pages (your machine)

The pages show every column of a step, with sliders to try thresholds on all rows.

1. Copy the work folder from the cluster (it holds the data: keep it out of version control):

   ```bash
   rsync -avzhP --exclude='*.tmp-*' <user>@<login host>:<cluster work dir>/ <local work dir>/
   ```

2. Install the CPU environment as above, and point `local_setting.sh` at the copy:

   ```bash
   export HFMT_PREPROCESS_WORK_DIR=<local work dir>      # holds wmt25_jpn-zho/
   export HFMT_PREPROCESS_RAW_DIR=/unused                # must be set; not read here
   export HFMT_PREPROCESS_HELDOUT_DIR=/unused            # must be set; not read here
   ```

3. Start the server and open http://127.0.0.1:8000/ :

   ```bash
   bash dataset_preprocessing/launch.sh serve dataset_preprocessing/conf/wmt25_jpn-zho.yaml
   ```

On a step's page:

- **Controls**: a slider or choice per column and the datasets to include. It opens with the
  step's configured filters set.
- **Charts**: what the other conditions keep; hover over a bar to see rows from it.
- **Rows**: the rows that are cut, or those that are kept; click a heading to sort.
- **Settings**: the conditions as `keep:` lines to paste into a filter.
- **Other steps**: tick a step at the top to add its columns and filters, and try them together.

The server answers this machine only. Without the shard text (`shards/shard-*.jpn|zho`) the pages
show every number but no rows.

## Adding a step

1. `steps/<type>/step.py`: a subclass of `Step` (`core/step.py`) that declares its `columns` and
   writes `compute`; filters and the report page come from the columns.
2. `steps/<type>/environment.yaml` if it needs packages of its own; add its name to `install.sh`.
3. `steps/<type>/test_step.py` and `README.md`.
4. An entry under `steps:` in the pipeline yaml.

## Tests

```bash
for t in dataset_preprocessing/core/test_*.py dataset_preprocessing/steps/*/test_step.py dataset_preprocessing/tools/test_*.py; do
    dataset_preprocessing/core/env/bin/python $t | tail -1
done
```

They use made-up sentences only. The page tests need `node` and skip themselves without it. The
model steps are tested with a made-up model here; their controls with the real model run in the
step's own environment on a GPU node (see "Install").
