# 17_dataset_preprocessing — plan

Status: the design is agreed, its defaults are confirmed, and nothing is implemented. No questions
are open. `todo.md` is generated from this file (groups A to Q).

This file says what will be built. The papers, quotations and measurements behind the choices are in
`evidence.md` next to this file, cited by keys such as [TeamJ24] and by section (1 to 4, A1 to A6).

## Decisions

- **Scope**: a pipeline for WMT25 Japanese → Chinese bitext in its own top-level folder,
  `dataset_preprocessing/`. Nothing under `egs/`, `hfmt/` or `conf/` changes. The raw folder is
  `$HFMT_PREPROCESS_RAW_DIR` and everything written goes under `$HFMT_PREPROCESS_WORK_DIR`.
- **Raw data** is an mtdata `train-parts/` folder: one line-aligned file pair per corpus, 21 corpora,
  27,415,580 pairs.
- **Orchestration is a small in-repo runner.** Data is split into shards; each step runs as an sbatch
  array over the shards that are not done yet; it submits and returns, like `egs/launch.sh`.
- **One interface for every step, in two passes.** Pass 1 (`compute`) generates the step's results and
  writes them to disk; it may be slow and is done once per row. Pass 2 (`filter`) chooses rows from
  those results and can be repeated at will, including relative rules such as "drop the 10 % longest".
- **A step takes the dataset or a subset of it, and its filter outputs a list of row ids.** A row id
  is (file id, line): the raw corpus file and the line number in it.
- **Every step produces a report** with statistics, charts and sample rows. The reports of the
  quality steps (`comet_quality`, `laser_similarity`, `labse_similarity`) also show the score against
  segment length.
- **Each step has its own directory.** Each GPU step has its own conda environment; the CPU steps
  share one.
- **One step at a time.** The developer launches a step by name, reads its report, sets its filter,
  and then decides which step to run next and on which rows. The config does not group or order
  the steps.
- **The starting order is cheap to expensive**: the CPU steps on everything, then
  `wmt22-cometkiwi-da`, LASER and LaBSE on the rows that survive, then the larger models on rows
  chosen from those reports. It may change with what the reports show. Any model can be run on any
  set of rows, and every value is computed once.
- **De-duplication matches the exact concatenated source and target by default.** Other modes are
  options, among them one-sided de-duplication that keeps the top N rows by a quality score.
- **Language id uses GlotLID** on CPU, with character counts next to the model's label. Simplified and
  Traditional Chinese are one "Chinese" for the label. Whether rows with a Traditional target are
  included is a setting of the language-id filter.
- **LASER is plain cosine similarity**; the margin score is out of scope. It runs on the cluster only.
- **LaBSE cosine similarity runs next to LASER**: the encoder the ja-zh papers filter with.
- **`length_statistics` also stores junk-rule columns** (non-letter share, matching numbers, matching
  brackets, repeated characters). No default filter uses them.
- **The quality steps record when a pair is longer than the model's input.**
- **The quality models are checked against published human annotations** of WMT24 ja→zh
  translations before the larger models are launched. Nobody here has to read Japanese or Chinese.
  (Not built: "As built" below.)
- **Text is never rewritten.** Exports come out in the format of the raw parts: line-aligned
  `<step>.<filter name>.jpn` and `.zho`.
- **Title corpora stay in the ingest.** The reports per corpus decide what happens to them: they
  are left out by `dataset_selection/selected`.
- **Every run on the data is on the cluster**, CPU steps included. Without Slurm (`LOCAL=1`) the
  pipeline runs only for tests and for developing the CPU steps on a small sample in Claude's
  sandbox. No model step runs off the cluster.
- **Slurm**: the `gpu` partition (4-day limit) for the model steps and the `cpu` partition (no time
  limit) for everything else. One user runs at most 4 GPUs at once, of type a100, l40s or v100.

## As built (2026-12-21)

Where the code differs from the decisions above and from the sections below. The sections keep
their first text, for the reasons behind it; each difference is also noted where it stands.

- **Datasets are left out by a step**, `dataset_selection` (a `dataset` column and the filter
  setting `exclude_file_ids`), not by a `corpus` condition in every filter. The title corpora and
  the software interface strings are left out by `dataset_selection/selected`.
- **`deduplicate` counts copies among the selected datasets**, and its filter is `strict`: loose
  text, the pair and each side on its own, and the loose held-out comparison.
- **The filters are chained**: `dataset_selection/selected` → `deduplicate/strict` →
  `length_statistics/strict` → `language_id/jpn_cmn` → the filters on the model scores, which are
  entries of `xcomet_xxl` with conditions on the other steps' columns (`<step>.<column>`).
- **`export` replaced the subset recipe** (section 8): the rows of one filter's row list as two
  text files. No sorting, pool, sample or seed, and no report of its own.
- **The check against published annotations (section 9) is not built**, and neither are its two
  tools nor its pipeline yaml. Dropped on 2026-12-21: the developer chose the thresholds on the
  report pages, with the six model scores side by side.
- **The reports are pages served from all rows** (section 7), one per step, with other steps'
  columns added by tick boxes.

Measured on the full data (`status` on the work folder as pulled on 2026-12-21; counts only):

| Filter | Rows in | Rows kept | Kept |
|---|---|---|---|
| `dataset_selection/selected` | 27,415,580 | 24,158,447 | 88.1 % |
| `deduplicate/strict` | 24,158,447 | 17,058,332 | 70.6 % |
| `length_statistics/strict` | 17,058,332 | 5,516,294 | 32.3 % |
| `language_id/jpn_cmn` | 5,516,294 | 1,920,792 | 34.8 % |

| Step | Rows per second per task | Rows with a value |
|---|---|---|
| `dataset_selection` | 389,337 | 27,415,580 |
| `deduplicate` (one task) | 20,877 | 24,158,447 |
| `length_statistics` | 25,477 | 27,415,580 |
| `language_id` | 3,449 | 27,415,580 |
| `cometkiwi22` | 1,808 | 1,920,792 |
| `labse_similarity` | 1,166 | 1,920,792 |
| `laser_similarity` | 2,725 | 1,920,792 |
| `cometkiwi23_xl` | 412 | 1,920,792 |
| `xcomet_xl` | 347 | 1,920,792 |
| `xcomet_xxl` | 140 | 1,920,792 |

The model steps have a value for the rows that `language_id/jpn_cmn` keeps; their speeds are of
those runs, one GPU per task, with the precision (half) and the batch sizes of the pipeline yaml.
The GPU memory each model used and the GPU type of each launch were not recorded.

## Starting point

**Raw data** (`data/train-parts`, counted in the sandbox). File names are
`<corpus>.<language>`; the corpus name ends in `-jpn-zho`, `-jpn-zho_CN` or `-zho-jpn`, and the Chinese
extension is `.zho` or `.zho_CN`. Bytes per pair is both sides together (a kana or Han character is 3
bytes).

| Corpus | Pairs | Share | Bytes per pair |
|---|---|---|---|
| OPUS-ccmatrix-v1 | 12,403,136 | 45.2 % | 136 |
| KECL-paracrawl-2wmt24 | 4,602,328 | 16.8 % | 364 |
| OPUS-multiccaligned-v1 | 4,280,695 | 15.6 % | 143 |
| LinguaTools-wikititles-2014 | 1,661,283 | 6.1 % | 38 |
| OPUS-xlent-v1.1 | 1,396,116 | 5.1 % | 39 |
| Facebook-wikimatrix-1 | 1,325,674 | 4.8 % | 195 |
| OPUS-opensubtitles-v2024 | 1,267,153 | 4.6 % | 70 |
| 13 small corpora (bible, kde4, paracrawl-2, openoffice, wikimedia, qed, ted2020, tanzil, php, news_commentary, ubuntu ×2, gnome) | 479,195 | 1.7 % | |
| Neulab-tedtalks_train-1 | 0 (two empty files and a `.meta.jsonl.gz`) | | |
| **Total** | **27,415,580** | | 4.5 GB in all |

Measured on the files: the two sides of every corpus have the same number of lines, and no line
contains a carriage return.

What the corpus list implies (from what these corpora are and the sizes above, not from reading text):
- **11 % of the rows are titles and entity names, not sentences** (wikititles + xlent, 3.06M rows; about
  6 characters per side at 38 bytes per pair). Language id and quality estimation are both unreliable
  on strings that short (R4).
- **CCMatrix and WikiMatrix (50 % of the rows) were mined with LASER margin scores**, so a LASER score is
  partly circular on them (R7).
- **Overlap between corpora is likely**: paracrawl-2 next to paracrawl-2wmt24, ubuntu with `zho` and
  `zho_CN`, ted2020 next to qed. De-duplication needs a rule for which copy survives.
- **The two largest corpora arrive already filtered** (`evidence.md` section 2): CCMatrix by LASER
  margin and two language identifiers, and `KECL-paracrawl-2wmt24`, which by name and size is
  JParaCrawl Chinese v2.0, by a Bicleaner model at 0.5 and LaBSE cosine at 0.7. Their scores from
  those models are therefore partly selected already.
- **Per row, JParaCrawl Chinese is the strongest source**: in its authors' experiment its 4.6M pairs
  trained as good a ja→zh model as CCMatrix's 12.4M, and WikiTitles, WikiMatrix and OpenSubtitles
  together a far weaker one ([JPC24]). The reports per corpus should be read with that in mind.

**Environments** (from PyPI metadata; nothing installed yet):
- `unbabel-comet` 2.2.7 needs `transformers<5`, `numpy<2`, `huggingface-hub<1`. The `hfmt` env has
  Transformers 5.8.0 on Python 3.13. **COMET cannot share the `hfmt` env.**
- `laser-encoders` 0.0.2 needs `fairseq>=0.12.2`. fairseq 0.12.2 (2022) pins `hydra-core<1.1` and
  `omegaconf<2.1`. **Suspected, untested:** it fails to import on Python 3.11 and later, so LASER needs
  Python 3.10 at most, and it may not resolve next to COMET.
- `fasttext` 0.9.3 is a source build (needs a C++ compiler).
  GlotLID's model card recommends `fasttext-turbo`, a drop-in replacement with prebuilt wheels.
- **GlotLID** (model card and `languages-v4.md`): a fastText model. The current
  `model.bin` is v4: 2060 labels, trained partly on short spans of 5 to 40 characters, about 10,000
  lines per second on one CPU thread by the authors' measurement (a smaller v4 model does about 43,000
  and is less accurate between closely related languages). Licence: Apache 2.0 plus notices.
  Its labels for this pair are `jpn_Jpan` and `cmn_Hani`; other Chinese varieties are `yue_Hani`,
  `lzh_Hani`, `wuu_Hani`, `hak_Hani`. **There is no Simplified/Traditional label.** On the authors'
  own test split `jpn_Jpan` has F1 0.994, and `cmn_Hani` has recall 0.986 and precision 0.67 (text of
  other Chinese varieties is often labelled Mandarin).
- The sandbox has conda (miniforge) and `uv`.
- Compute nodes reach the Hugging Face hub (`features/16_cpt/todo.md` records a job downloading a
  checkpoint).
- The sandbox has 14 cores, 17 GB of memory, Python 3.14 and PyYAML; numpy and pyarrow are not
  installed. No GPU and no Hugging Face token.
- `data/` is not in `.gitignore` and shows as untracked. It must be added before any `git add`.

**Cluster** (collected by the developer on a login node, 2026-12-09):

| | |
|---|---|
| `gpu` partition (the default) | 4-day time limit. 19 a100 (40 GB and 80 GB cards both exist), 16 l40s, 110 v100; also h100 and h200 |
| `cpu` partition | 23 nodes, 40 or more cores and 185 GB or more memory each, no time limit |
| Per-user limit | 4 GPUs at once in total, from a100, l40s and v100. h100 and h200 are not available to this account. No limit on jobs running or submitted |
| Arrays | `MaxArraySize` 10100, `MaxJobCount` 10000: far above the roughly 110 shards |
| GPUs free when checked | a100 0 of 19, l40s 12 of 16, v100 72 of 110 (`tools/gpu_free.sh`) |
| Disk | over 600 GB free for the work folder |

- **The A100s were all in use when checked**, so a step must not be tied to one GPU type: the type
  is a setting per step and can be changed per launch (section 5).
- Not collected: the V100s' memory and whether a C++ compiler is present. They are checked when
  the environments are installed. `install.sh` assumes the `conda` command is available in the
  shell it is run from (after `source install/path.sh`, for example); nothing else uses conda.
  The machine-specific settings are three folders in `local_setting.sh`: raw, work and held-out.

**Launch conventions to follow** (`egs/launch.sh`, `egs/job.sh`): submit and return; `LOCAL=1` runs
here; `DRYRUN=1` prints the sbatch command; `--requeue --open-mode=append`; a GPU job waits until its GPU
is usable; machine-specific paths come from an untracked `local_setting.sh`.

### What the research says

`evidence.md` sections 1 to 4 survey the papers step by step: what they do, why, and the
trade-offs. No paper measures a preprocessing filter on Japanese–Chinese, and almost all measure NMT
trained from scratch, so published thresholds are starting points for reading our reports, not
settings. What the design takes from it:

- **Rules before models.** Quality and embedding models keep wrong-language pairs and untranslated
  copies ([Peter23], [Zouhar24], [Herold22]), and copies are the most damaging noise ([KK18]). The CPU
  steps run first and filter identical sides, language and kana.
- **Length and ratio limits matter least** ([FE25], [OF20]) and short pairs are not harmful in
  themselves ([KK18]), so they are set from the reports, in **characters**: neither language has
  spaces, and published limits are in words or tokens.
- **Exact pair de-duplication is what everyone does** and is the default. Looser matching ([BF20],
  [NLLB22], [FE25]) and one-sided removal ([FE25], [ST23], [UvA24]) have support and stay options.
- **Language id needs a character rule next to the model** ([TeamJ24], [NLLB22], [OpenLID23]).
- **Quality scores are used for relative cuts on our own data**: thresholds do not transfer between
  language pairs ([Zouhar24]), the models were not trained on ja-zh, and on ja→zh the larger models
  are not shown to rank better (R6). Score bands with an upper limit appear twice ([NTTSU25]:
  CometKiwi-22 0.5 to 0.88; [NTTSU24]: LaBSE 0.4 to 0.9); the default filter allows both ends.
- **Embedding similarity comes from two encoders.** LASER is in the request; LaBSE is what the
  ja-zh papers filter with, it has published thresholds for plain cosine (0.5 to 0.7), and it did
  not mine CCMatrix and WikiMatrix (R7).
- **Junk rules are cheap and common** (non-letter share, numbers, brackets, repeated characters),
  but their thresholds come from Latin-script data, so they are columns without a default filter.
- **LLM fine-tuning has been done on anything from 10K to 10M pairs**, and more mined data has hurt
  ([ALMA24], [NTTSU25]), so training sets are built at several sizes (section 8, R18).

## Design

### Terms

- **Row**: one sentence pair. **Row id**: `(file_id, line)`, the number of its raw corpus file and its
  line number in that file, counted from 1 (so `sed -n '<line>p'` on the raw file shows it).
- **Row list**: a file of row ids. `all` is every ingested row; every filter is a row
  list. Row lists are what steps take as input and what filters give as output.
- **Shard**: a fixed block of consecutive rows (default 250,000, so about 110 shards), stored as two
  line-aligned text files. Shards are how the work is stored and parallelised; they are not part of a
  row's identity.
- **Step**: one module with two passes. **Pass 1, `compute`**, adds **columns** (one value per row) and
  is done once per row. **Pass 2, `filter`**, reads columns and writes a row list. A step never changes
  text.
- **Work unit**: one (step, shard) of pass 1. It is the unit of tracking, resume and parallelism.
- **Export**: a row list written out as training files (section 8).

Why pass 1 only adds columns and pass 2 only writes row lists: steps stay independent of each other
and of their order, a new step never invalidates an old one, every row keeps all its values for
analytics, and "which rows are good" can be changed in seconds without recomputing anything.

### The step interface

Every step type implements the same three methods; the core supplies defaults for the last two.

| Method | Pass | Input | Output | Cost |
|---|---|---|---|---|
| `compute(rows)` | 1 | the text of the rows of one shard that have no value yet | the step's columns for those rows | may be slow; once per row |
| `filter(table, parameters)` | 2 | the step's columns (and any other step's) for a row list, plus parameters | which rows are kept | seconds to minutes; repeatable |
| `report_sections(context)` | when the report job runs | the columns of every step for the report's rows | what the step adds to its report page (tables, charts as pictures, numbers for `statistics.json`) | seconds to minutes |

- **Input is always a row list**: `all`, the output of any filter (`<step>/<filter name>`),
  or several of these, meaning the rows that are in every one of them.
- **Filter output is always a row list**: the ids of the rows that are kept.
- **The default `filter`** applies conditions to columns, so most steps need no filter code:
  - fixed: `equals`, `in`, `at_least`, `at_most`;
  - relative to the input row list: `drop_top_fraction`, `drop_bottom_fraction`, `keep_top_rows`,
    `keep_bottom_rows`. "Drop the 10 % longest" is `{column: source_characters, drop_top_fraction: 0.10}`.
    The value the fraction resolves to is written into the filter's output, so the result is reproducible.
  - All conditions must hold. Each relative condition is resolved on the filter's input rows, not on
    what the other conditions left, so their order does not matter.
  - Rows that tie with a threshold are kept. A relative condition therefore never chooses between
    equal rows; it may keep slightly more rows than asked for, never fewer. A fraction of the rows
    is rounded down.
  - A value that is not a number fails every numeric condition and is left out of the ranking.
  - A column of another step is written `<step>.<column>`; the step must be in the pipeline.
- **The report page of a step** (section 7) needs no step-specific code: per column its numbers,
  a chart, and controls to try conditions on it. A step overrides `filter` or adds report
  sections only for what is specific to it (`deduplicate` adds a table; the quality steps add length
  statistics to the report).
- **A step declares its columns** with their types. A column can be kept out of reports (a hash has
  no distribution worth showing).
- **A filter setting of a step is a condition too** (added 2026-12-16 with `language_id`): a step
  whose filters have a setting of their own turns it into conditions (`Step.filter_conditions`),
  which the default filter applies with those under `keep:`. So `filter.yaml` records what the
  setting passes, and the step's report page shows it as a set control like any other. A step
  that overrode `filter` instead would lose the page's controls for all of its conditions.

### One step at a time

The developer launches one step, reads its report, sets its filter, and decides what to run next
and on which rows. Nothing in the config groups the steps or fixes their order. The table is the
order the work starts in, cheapest first; it may change with what the reports show.

| Starting order | Steps | Hardware | Rows to start with |
|---|---|---|---|
| First | `length_statistics`, `deduplicate`, `language_id` | `cpu` partition | `all` (27.4M rows) |
| Then | `cometkiwi22` (`wmt22-cometkiwi-da`, 0.6B parameters); `laser_similarity`; `labse_similarity` (LaBSE, 0.5B) | up to 4 GPUs of any allowed type | the rows the CPU steps' filters keep |
| Later, if the reports and the check of section 9 support it | `cometkiwi23_xl` (`wmt23-cometkiwi-da-xl`, 3.5B); `xcomet_xl` (`XCOMET-XL`, 3.5B); `xcomet_xxl` (`XCOMET-XXL`, 10.7B) | up to 4 GPUs; `xcomet_xxl` on a100 or l40s (R2) | decided from the earlier reports |

- **Every step names its own input**: `input:` in the yaml, or `--rows` on the command line. Any
  step can be run on any row list, and a new checkpoint is a few lines of yaml.
- **The CPU steps come first.** They need no GPU and no gated model.
- **The CPU steps' filters** drop only rows that are wrong whatever the use: empty side, repeated
  pair, identical source and target, a match with a held-out line, wrong language on either side, a
  Traditional Chinese target (a filter setting). Length and ratio limits, including relative ones
  for outliers, are added once the reports show the distributions.
- **Between steps** the developer reads the report, sets the filter parameters, runs the filter,
  and chooses the next step and its rows. The title corpora are decided the same way: the CPU
  steps' reports show how many of their rows are kept before any GPU time is spent on them.
- **The first GPU steps score every row the CPU steps' filters keep.** It is done once and the GPU
  hours are available. The inputs of the larger models are decided when those reports are read; any
  of them can be pointed at all rows by changing its `input`.
- **Each step starts small**: a CPU step on the sample (section 6), a GPU step on one pilot shard
  (`LIMIT_SHARDS=1`), then the full data.
- **The larger models wait for the check against published human annotations** (section 9).
  Not built: they were run on the rows of `language_id/jpn_cmn` after `cometkiwi22`.

### Pass 1 results are computed once

- **A column is a store keyed by row id.** Running pass 1 means "make sure these rows have a value":
  rows that already have one are skipped, the others are computed and merged into the shard's file.
- **The input of a run** is the step's `input:` in the pipeline yaml or `--rows <row
  list>` on the command line.
- **Changing the input never recomputes anything.** A looser filter upstream or a second subset only
  adds the rows that have no value yet. So `xcomet_xxl` can be run on a 300k subset today and on the
  a larger shortlist next week, and the 300k rows are scored once.
- **A value becomes stale only when what produces it changes**: the step type, the checkpoint or the
  numeric precision. That is the step's fingerprint. Batch size, the input and Slurm settings are not
  part of it. A different checkpoint gets a new step name instead, so both columns exist.
- **Filters and reports read columns at the time they run**, so rows scored later by another
  model show the new column without anything being rewritten.
- Any other line-aligned file pair (a dev set, an existing training file) can be processed by ingesting
  it as its own pipeline: a yaml with another name and raw folder.

### 1. Directory and environments

```
dataset_preprocessing/                 # own top-level folder; nothing under egs/, hfmt/ or conf/ changes
├── README.md
├── launch.sh                          # launch.sh <ingest|compute|filter|report|serve|export|status> <pipeline yaml> [...]
├── job.sh                             # one job: the step's env first on PATH, then a worker or a single job
├── install.sh                         # install.sh <cpu|comet_quality|laser_similarity|labse_similarity>
├── local_setting.sh.example           # HFMT_PREPROCESS_{RAW,WORK,HELDOUT}_DIR: the only settings
├── core/                              # Python package shared by all steps
│   ├── config.py                      # dataclass schema, yaml loading, fingerprints
│   ├── atomic.py                      # atomic file writes
│   ├── store.py                       # work-folder layout, columns, done-markers, load_table
│   ├── rows.py                        # row ids and row lists
│   ├── step.py                        # the step interface: columns, compute, filter, report sections
│   ├── filtering.py                   # the default filter (conditions), filter.yaml
│   ├── report.py                      # the report job: statistics.json, chart pictures, the steps' sections
│   ├── report_lengths.py              #   the length statistics that the scoring steps add to their pages
│   ├── scoring.py                     # helpers shared by the model steps (rows with text, token counts, cosine)
│   ├── report_engine.py               # what a step's page is answered with: conditions applied to all rows
│   ├── report_server.py               # launch.sh serve: the index, a page per step, and what the pages ask
│   ├── report_page.html               #   the page of a step (controls, charts, rows to read); it asks the server
│   ├── runner.py                      # plans a launch (pending work units, sbatch options), status
│   ├── worker.py                      # one array task: computes its share of the pending shards
│   ├── ingest.py  export.py
│   ├── requirements.txt               # PyYAML, numpy, pyarrow, matplotlib
│   ├── environment.yaml               # the shared CPU environment: the above plus GlotLID's fastText
│   ├── env/                           #   that environment, installed (untracked)
│   └── test_*.py                      # standalone, no torch
├── steps/
│   ├── length_statistics/             # every step directory holds:
│   │   ├── step.py                    #   the step class
│   │   ├── test_step.py               #   its tests
│   │   └── README.md                  #   columns, filter parameters, what its report shows
│   ├── deduplicate/
│   ├── language_id/                   #   also holds OpenCC's two character tables (opencc/)
│   ├── comet_quality/                 # one directory for all COMET checkpoints (CometKiwi, xCOMET);
│   │   ├── environment.yaml           #   a GPU step also holds its own conda environment
│   │   └── env/                       #   installed by install.sh (untracked)
│   ├── laser_similarity/              # the same
│   └── labse_similarity/              # the same
├── tools/
│   └── compare_sample_with_full.py    # a step's values for the sampled rows: sample against full pipeline
└── conf/
    ├── wmt25_jpn-zho.yaml             # the pipeline: files, shard size, sample, steps, inputs, filters
```

- **A step declares its own yaml keys** in its `step.py`, as three constants: `STEP_SETTINGS` (keys
  of the step entry, such as `model`), `FILTER_SETTINGS` (keys of its filters, such as
  `include_traditional`) and `FINGERPRINT_SETTINGS` (the step settings that change its values). The
  config check reads them without importing the step, so any key no step declares fails before
  launch. Step and filter names cannot contain a dot, since a column is written `<step>.<column>`.
- **A step is a directory.** Adding one means adding a directory and an entry in the pipeline yaml;
  `type: comet_quality` in the yaml finds `steps/comet_quality/step.py`. Existing steps and their
  output are untouched.
- **One directory per step type.** The four COMET checkpoints are four entries in the yaml using the one
  `comet_quality` directory and environment.
- **Four environments.** A step whose directory holds an `environment.yaml` runs in its own
  environment; a step without one runs in the shared CPU environment.
  - `cpu` (`core/environment.yaml`): the core packages plus GlotLID's fastText. Used by
    `length_statistics`, `deduplicate`, `language_id`, and by `filter`, `report` and `export`.
  - `comet_quality`, `laser_similarity`, `labse_similarity`: one each, with its own torch, so a
    dependency problem in one cannot block another.
  - `bash dataset_preprocessing/install.sh <name>` creates an environment in the `env/` folder next
    to its definition. `job.sh` uses it by path (it puts the environment's `bin/` first on `PATH`;
    there is no `conda activate`, so a job needs no conda), so there are no environment names to collide
    or to remember.
  - There is no setting for another location (decided 2026-12-10, to keep the cluster setup to
    the three folders in `local_setting.sh`). If the repo's filesystem ever runs short, an `env/`
    folder can be a symbolic link to a folder elsewhere.
- **The core imports only the standard library, PyYAML, numpy, pyarrow and matplotlib**, and every
  `environment.yaml` includes `core/requirements.txt`, so the core runs inside every environment.
  Model libraries are imported inside their step.
- **Config is plain YAML read into dataclasses, not Hydra or OmegaConf.** fairseq pins `omegaconf<2.1`,
  so a core that needs a recent OmegaConf could not be imported in the LASER environment. `${env:NAME}`
  is expanded by a small function; an unknown key or a missing variable fails before anything is
  submitted.
  - Top-level keys of a pipeline yaml: `name`, `raw_dir`, `work_dir`, `heldout_dir` (optional),
    `source_language`, `target_language` (the extensions of the shard and export files),
    `shard_size`, `sample`, `report` (`sample_rows`, `length_bands`), `single_job_slurm` (the
    resources of `ingest`, `filter`, `report` and `export`), `files`, `ignore`, `steps`.

### 2. Work folder

Everything the pipeline writes goes under `$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/`, outside version
control.

```
pipeline.yaml  git_rev                          # resolved config as launched
shards/files.tsv                                # file_id, corpus name, source file, target file, lines
shards/manifest.json                            # per file: size, mtime, line count; shard layout
shards/shard-00000.jpn  shard-00000.zho         # text, copied once at ingest
shards/shard-00000.parquet                      # file_id, line of each row of the shard
steps/<step>/columns/shard-00000.parquet        # pass 1: that step's columns for the shard
steps/<step>/columns/shard-00000.done.json      #   rows with a value, seconds, host, job id, fingerprint
steps/<step>/columns/shard-00000.failed.json    #   the error of the shard's last attempt, if it failed
steps/<step>/logs/compute-<launch>.json         # the plan of one launch: the shards of each task, its input
steps/<step>/logs/compute-<launch>-task<n>.log  #   and one log per task; filter-<name>-<launch>.log
logs/ingest-<launch>.log  report-<launch>.log
steps/<step>/filters/<filter name>/kept.parquet # pass 2: the row list (file_id, line)
steps/<step>/filters/<filter name>/filter.yaml  #   input, parameters, resolved thresholds, counts
report/statistics.json  sections.json  figures/ # the report job: numbers, and what the steps add to their pages (section 7)
exports/<step>.<filter>/                        # training files of a row list, export.yaml
```

- **Columns are Parquet**, written and read with `pyarrow` (typed columns, compressed, readable with
  pandas or duckdb). In memory they are numpy arrays; pandas is not needed by the pipeline.
- **One file per (step, shard)**, because steps are written at different times by different jobs and a
  Parquet file cannot gain a column in place. A file holds the rows that have a value, in the
  shard's row order, with their `file_id` and `line`; it may hold only some of the shard's rows.
  Outside tools can join the output of several steps on those two columns, and a file whose rows
  are not the shard's rows in the shard's order is refused on read.
- **A work unit is done when its `.done.json` exists.** Output is written to a temporary name and
  renamed, and the marker is written last, so a killed job leaves no half-written shard.
- **A work unit is pending for a run when an input row in that shard has no value.** The marker records
  how many rows have one, so `status` can show rows computed against rows asked for.
- **Fingerprint**: a hash of what produces a step's values ("Pass 1 results are computed once"). A
  marker whose fingerprint differs from the current config is **stale**: `status` reports it, and
  `compute` refuses the step unless given `--rerun-stale`.
- **A filter's output records what it was made from** (its input row lists and parameters). `status`
  marks it out of date when an input changed afterwards; rerunning it is cheap.

### 3. Ingest

`launch.sh ingest <pipeline yaml>`: one CPU job, run once per pipeline.

- **The pipeline yaml lists the corpus files with their `file_id`**, so the same file has the same id on
  every machine and in the sample and the full pipeline. A row id from the sandbox is therefore valid
  on the cluster. A file in `$HFMT_PREPROCESS_RAW_DIR` that is neither listed nor matched by a
  pattern under `ignore:` stops the ingest, as do unequal line counts. A zero-line file is skipped
  and reported. The raw folder also holds mtdata's `.valid.*` markers and one `.meta.jsonl.gz`;
  both are ignored by pattern.
- The order of the list is the order of the rows, and the default tie-break of de-duplication: the
  first copy survives. The order (file ids 1 to 21): news_commentary, ted2020, qed,
  paracrawl-2wmt24, paracrawl-2, wikimatrix, ccmatrix, multiccaligned, opensubtitles; then
  wikimedia, bible_uedin, tanzil, kde4, openoffice, php, gnome, the two ubuntu files, and last the
  two title corpora (wikititles, xlent) and the empty tedtalks.
- Only the line feed ends a line, so a stray carriage return inside a line cannot shift the
  alignment. Text is copied unchanged, byte for byte. A line that is not valid UTF-8 stops the
  ingest with its file and line number; all 42 raw files were checked and are valid.
- **Sampling is one setting.** The pipeline yaml has a block
  `sample: {fraction: 0.001, minimum_rows_per_corpus: 200, seed: 1, shard_size: 5000}`, ignored unless
  a command is run with `SAMPLE=1`. With it, the pipeline name gets `_sample` appended (so the sample
  has its own work folder), ingest takes a random set of line numbers per file, the same on both
  sides, in file order, and the small shard size exercises resume and the shard split. Not the first
  N lines, since some corpora are sorted by a score. 0.001 gives about 30,000 rows. A sampled row
  keeps its real `(file_id, line)`.
- Refuses to run over an existing manifest, and over shards left by an ingest that did not finish.
  A changed raw file (size or mtime) is reported by `status`.
- `shard_size` (default 250,000) is fixed at ingest. The full pipeline is a few thousand files (220
  text files, then one Parquet file and one marker per step and shard). Ingest warns above 2,000
  shards, where the file count would pass 40,000.

### 4. Steps

| Step directory | Pass 1 columns | Pass 2 filter |
|---|---|---|
| `length_statistics` | source and target length in characters, length ratio, `source_equals_target`, `has_empty_side`; junk-rule columns (below) | default (conditions) |
| `deduplicate` | per comparison, the earlier rows with the same pair, source or target; whether a side equals a held-out line; the hashes | default (conditions) |
| `language_id` | per side: GlotLID label and its probability, kana and Han character counts; target: script (Simplified, Traditional or undetermined) and the two counts behind it | default (conditions) plus the `include_traditional` setting |
| `laser_similarity` | `cosine` | default (conditions) |
| `labse_similarity` | `cosine`, `input_truncated` | default (conditions) |
| `comet_quality` (`cometkiwi22`, `cometkiwi23_xl`, `xcomet_xl`, `xcomet_xxl`) | `score`, `input_tokens`, `input_truncated` | default (conditions) |

**`length_statistics`**
- Lengths are counted in characters, on the text as it is.
- `has_empty_side` is true for a side with no characters or with whitespace only. `length_ratio`
  (source ÷ target) has no value for such a row, so the row fails any condition on the ratio.
- `source_equals_target` compares the strings as they are.
- **Junk-rule columns** find rows that are not sentences: lists of numbers, markup, repeated
  characters (`evidence.md` 3.1). They are computed on a Unicode NFKC copy of each side, which turns
  full-width digits and brackets into the ordinary ones.

  | Column | Meaning |
  |---|---|
  | `source_non_letter_share`, `target_non_letter_share` | share of the side's characters, whitespace aside, that are not letters. Kana and Han characters are letters |
  | `numbers_match` | the digit sequences on the two sides are the same, in any order. Separators inside a number are removed first |
  | `brackets_match` | the two sides have the same number of brackets: `()[]{}【】〔〕` |
  | `source_longest_repeated_run`, `target_longest_repeated_run` | the longest run of one character repeated |

  - **No default filter uses them.** Published thresholds (over 50 % non-alphabetic [BAI22], under
    70 % alphabetic [ST23]) were set on Latin-script data; ours are set from the report.
  - Numbers written in kanji are not parsed, since the same characters are ordinary words. So `3人`
    against `三人` counts as a mismatch, and `numbers_match: false` is a hint, not proof.
  - Corner brackets `「」『』` are quotation marks in Japanese and are not counted.
  - Decided while building: a combining mark counts with its letter; a separator counts as part
    of a number only between digits, and a decimal point is one (`3.5` and `35` give the same
    digits); brackets are compared by their total number, whatever their kind; a repeated run may
    be of any character, whitespace included.
- **Speed**: 25,477 rows per second per task on all 27,415,580 rows on the cluster's `cpu`
  partition (2026-12-10), so about 18 minutes of task time, a little over 2 minutes with the yaml's
  8 tasks of one CPU. The sandbox gave about 70,000 on the 0.1 % sample.

**`deduplicate`** (changed on 2026-12-15, after the first report was read: every comparison is a
column with a control on the report page, as for `length_statistics`, instead of a line in a table)
- **Columns.** Per comparison, how many rows before a row have the same text:
  `<match>_<text>_earlier_copies`, 0 for the first row of a group. `<match>` is `pair`, `source` or
  `target`; `<text>` is one of three levels, so nine columns:
  - `exact`: the strings as they are.
  - `normalised`: Unicode NFKC, whitespace collapsed, case folded.
  - `loose`: normalised, then every digit replaced by 0 and punctuation, symbols, control characters
    and whitespace removed. This is the cc_net normalisation that text-dedup ships
    (`utils/preprocess.py`), plus whitespace removal because neither language uses spaces.
- **Held-out lines.** Three flags, `equals_heldout_<text>`: the source equals a line of a held-out
  source file or the target a line of a held-out target file. The files are the step's
  `heldout_files`, under `heldout_dir` (`$HFMT_PREPROCESS_HELDOUT_DIR`, the folder holding
  `wmt24pp/` and `wmt_devsets/`): WMT24++ (dev) and the WMT24 test set, as `egs/wmt25/jpn-zho` uses
  them. Whole lines only: a training sentence inside a longer dev paragraph is not found.
- **The nine hashes** (64 bits, the pair as the source, a line break, the target) are stored too
  and kept out of the report. At 27M rows a false collision has a probability of about 2 in 100,000.
- **Pass 1 is one task that reads every shard**, since a row's count depends on all rows before
  it ("before" is the order of `files:`). Copies are counted among all ingested rows, whatever
  rows the step is asked for. Hashing all rows took 290 s in one process in the sandbox; the
  cluster hashed about 55,000 rows per second per task (2026-12-15), so about 8 minutes.
- **Pass 2 is the default filter.** One row of every group is `at_most: 0` on a count, N rows
  `at_most: N-1`. The pipeline's filter:
  ```yaml
  exact_pair:
    input: all
    keep:
      - {column: pair_exact_earlier_copies, at_most: 0}
      - {column: equals_heldout_exact, equals: false}
  ```
- **What this gave up.** The first version (commit `ca3b5c1`) had its own filter that grouped its
  input rows (`match`, `text`, `keep_per_group`, `rank_by`, `exclude_heldout`). It is removed, so:
  - a count says an earlier copy exists in the data, not in a filter's input. If another filter
    drops that copy, both are gone. Filters on the text alone treat exact copies alike, so
    `exact_pair` is not affected; one-sided and `loose` conditions are;
  - the best copy by a score is not chosen. One-sided de-duplication by quality would be a further
    count column, ranked by the score, once the scores exist.
- **Report additions**: one table, the exact pairs that datasets share. Everything else is on the
  page: each condition's counts in total and per dataset, and the rows it cuts.

*Measured in the sandbox* (all 27,415,580 rows, hashes only; "removed" keeps one row
per group):

| Match | Rows removed | Share | Largest group | Most affected corpora |
|---|---|---|---|---|
| `pair`, `exact` (default) | 687,540 | 2.5 % | 1,195 | ccmatrix 286,856; multiccaligned 197,008; openoffice 34.5 %, php 29.7 %, kde4 16.8 % of their rows |
| `pair`, `normalised` | 857,211 | 3.1 % | 1,195 | ccmatrix 416,409 |
| `pair`, `loose` | 2,601,772 | 9.5 % | 47,781 | ccmatrix 1,165,738; multiccaligned 734,488; wikititles 205,875; bible_uedin 75.2 % of its rows |
| `source`, `exact` | 6,108,524 | 22.3 % | 7,036 | multiccaligned 2,123,622 (49.6 %); ccmatrix 2,104,648; wikititles 1,097,048 (66.0 %) |
| `target`, `exact` | 5,086,947 | 18.6 % | 5,746 | ccmatrix 1,977,348; multiccaligned 1,311,576; wikititles 1,096,900 (66.0 %) |

- The `loose` level finds 1.9M more rows than `exact`, without any near-duplicate model. It also
  merges rows that differ only in their digits and rows that are only punctuation or numbers (the
  group of 47,781), so it is an option to read in the report first, not a default.
- One-sided matching removes about a fifth of the data and two thirds of the title corpus, which is
  why it stays an option with `keep_per_group` and `rank_by`.

- **text-dedup is not used.** Its near-duplicate matching splits text on spaces and punctuation, so
  it does not work on Japanese or Chinese sentences as it is, and its exact matching cannot keep N
  rows by score. Its text normalisation is the source of the `loose` level. Details: `evidence.md` A5.

**`language_id`**

Each choice is tied to a reference or a measurement in the table at the end of this step; the
quotations and counts behind it are in `evidence.md` A2 to A4.

- **Model: GlotLID v4** (`model.bin` from `cis-lmu/glotlid`), loaded with `fasttext-turbo` (or
  `fasttext`), with its full label set. CPU: at the authors' 10,000 lines per second per thread, 55M
  lines are about 1.5 thread-hours, so minutes on 14 cores. Unmeasured here until the sample run.
  - Built (2026-12-16): the step's settings name the file as `model_v4.bin` at a fixed revision
    of the repository (the same bytes as `model.bin` that day, 781 MB, 2,580 labels), and they
    are its fingerprint. The file is downloaded once, by the first task that needs it, into
    `<work_dir>/models/<repository>/<revision>/`; tasks that start together wait for that one.
    The place follows from `work_dir`, so there is no setting for it, and the sample and the
    full pipeline share the file. The model alone did about 28,000 made-up lines per second on
    one thread in the sandbox.
  - A side without text gets the label `no_label` and no probability.
- **Columns per side** (pass 1), each prefixed `source_` or `target_`: `label` and
  `label_probability` (the top label and its probability), `kana_characters`, `han_characters`.
- **Target script columns**: `target_traditional_only_characters` and
  `target_simplified_only_characters`, counted with full character tables, and `target_script`:
  `traditional` when the first count is larger, `simplified` when the second is, `undetermined` when
  they are equal (lines with only shared characters have 0 and 0).
  - Comparing the two counts, not testing for a single Traditional character, keeps a Simplified
    line that quotes one Traditional character or contains a character the table gets wrong.
  - Table source: OpenCC's character tables (`TSCharacters.txt` and `STCharacters.txt`,
    Apache 2.0), copied into the step directory. OpenCC is the tool the papers that handle the
    script name. The alternative is Unicode's Unihan variant fields.
- **`include_traditional`** is a setting of this step's filters. `false` drops the rows whose
  `target_script` is `traditional`; `true` keeps them. Undetermined rows are kept either way. It is
  pass 2 only, so switching it reruns the filter in seconds and recomputes nothing. The default is
  `false`, because the task's target is Simplified Chinese (`evidence.md` A4).
- **One filter**, cheap to rerun:
  ```yaml
  filters:
    jpn_cmn:
      input: all
      include_traditional: false    # true keeps rows whose target is Traditional Chinese
      keep:
        - {column: source_label, equals: jpn_Jpan}
        - {column: target_label, equals: cmn_Hani}
        - {column: target_kana_characters, equals: 0}
  ```
  Stricter rules on these columns (kana required in the source, a probability threshold) are
  conditions to add to the yaml once the report shows what they cost; they need no code.
  - As built (2026-12-16): the filter's input is `length_statistics/basic` (the CPU steps'
    filters are chained, as `basic` reads `deduplicate/exact_pair`), and the kana condition is
    written `at_most: 0`, which the report page has a control for. `include_traditional: false`
    is applied as the condition `target_script in [simplified, undetermined]`.
  - **A Traditional line is not always labelled `cmn_Hani`** (seen 2026-12-16 with the real model:
    one of nine made-up Traditional Mandarin sentences got `yue_Hani` with 0.91; their Simplified
    forms all got `cmn_Hani`). With `include_traditional: true`, the condition on `cmn_Hani`
    therefore still drops some Traditional rows; `target_label in [cmn_Hani, yue_Hani]` keeps
    them. How many rows this is on the data is in the report's "Labels per dataset" table.
  - **Short Chinese lines often get the label of another Chinese variety, or Japanese** (same
    day, real model): of 20 made-up Simplified Chinese words of two to four characters, 7 got
    `cmn_Hani`, 5 `wuu_Hani`, 2 `yue_Hani`, 1 `hak_Hani` and 5 `jpn_Jpan`. This is R4 seen on
    made-up words; its size on the data, where 11 % of the rows are titles, is in the report's
    "Label and its probability by line length" section, which gives per length band how many
    lines get the expected label. I4 (the summed probability of the Chinese varieties) would
    address it; a condition `target_label in [...]` with every Chinese variety is the version
    that needs no code.
- **Report additions**: label shares per corpus for each side; the rows where the label and the
  character counts disagree; the probability distributions by line length; per corpus, the rows the
  filter removes, the rows `include_traditional: false` removes, and the source rows without kana.

*Where each choice comes from:*

| # | Idea | From | Selection |
|---|---|---|---|
| I1 | Check kana next to the model's label | [TeamJ24], [NTTSU24] | **Adopted.** Kana counts are columns. Target with kana is dropped by the default filter: the reference has none, and it costs 0.5 % of rows. |
| I2 | Require kana in the source | [TeamJ24], [NTTSU24] | **Not in the filter.** It would drop up to 9.1 % of rows, and 42 to 46 % of the two title corpora, where a Japanese title written only in Han characters is valid. The column exists, so it is one condition to add once the title corpora are decided. |
| I3 | A confidence threshold on the label | [LanBridge22] 0.8, [GlotLID23] "say, 70%" | **Not in the filter.** [GlotLID23] states that a higher threshold costs recall, and 11 % of rows are short titles. The probability columns exist, so a threshold is one condition to add, read off the distribution by line length in the report. |
| I4 | Sum the probabilities of related varieties | [GlotLID23] section 4 | **Left for later**: it needs another column. It would keep a Mandarin line whose probability is split with another Chinese variety. |
| I5 | Keep the full label set, do not restrict to the two expected languages | [GlotLID23] section 2 | **Adopted.** A restricted set forces Korean, English or Cantonese lines into one of the allowed labels. |
| I6 | Drop identical and near-identical sides | [TeamJ24] rule 1, [UvA24] 75 % | **Identical: already in `length_statistics`** (0.9 % of rows). **Near-identical: left for later.** The 75 % figure is for words and cannot be copied: Japanese and Chinese legitimately share Han characters. |
| I7 | Share of characters outside the expected scripts | [LanBridge22], [Yishu23] at 0.4 | **Left for later**: it needs another column. |
| I8 | Do not trust the label alone between close languages | [WMT25F] on Serbian | **Adopted.** The report lists where the label and the character counts disagree. |
| I9 | Run language id before quality estimation | [UvA24] citing Peter et al., [WMT25F] | **Adopted** (the CPU steps run before the model steps). The two sources differ on how badly a quality-estimation model scores copies: weak at detecting them in [UvA24]'s citation, clearly lower scores in [WMT25F]'s Table 7. Neither measured ja-zh, where the two sides share characters. The pilot shard settles it: score the identical-side rows with `cometkiwi22` and compare with the rest. |
| I10 | Convert Traditional Chinese to Simplified | [TeamJ24], [Salamandra25], [HWTSC21], [LanBridge22], [Yishu23] | **Not adopted: text is never rewritten.** Traditional rows are included or excluded by the `include_traditional` filter setting; converting them is left for later. |
| I11 | Use the same step on model outputs to find wrong-language translations | [WMT25F] | **Not in this feature.** The step only reads bitext rows; noted as a later use. |

- **On the choice of GlotLID itself**: it is the developer's decision, and no WMT paper read here
  uses it. What supports it: it is a fastText model, so it drops into the same place as the tool the
  papers use; its authors report it ahead of fastText's own model when F1 and false positives are
  balanced; its label set is broader (I5). What does not: its reported advantage is for
  low-resource corpus creation, and I found no result in the paper specific to Japanese or Mandarin.

**`comet_quality`**
- One step directory, parameterised by `model:`. All four COMET rungs are entries in the pipeline yaml
  from the start; none runs until it is launched.
- Input per row: source and target as `src` and `mt`. One `predict` call per shard. xCOMET also
  returns error spans; only the score is stored.
- Half precision by default on GPU: it gives the same scores to three significant figures and is
  about 30 % faster ([Zouhar24]), and it halves the memory the largest model needs (R2). The
  `unbabel-comet` version is pinned in the step's environment, because scores change between
  versions ([Zouhar24]).
  - As built (2026-12-16): the version is 2.2.7, whose `predict()` has no precision option (read
    in its source). The step calls `model.half()` on the loaded checkpoint when a GPU is there.
    **Suspected to work, untested**: the control in the step's `test_step.py` compares half with
    full precision on the cluster; `precision: full` in a step's entry switches it off.
  - A pair with an empty side gets no score: a model gives an empty target 0.32 to 0.54
    ([Zouhar24]), which would look like a result.
- **Pairs longer than the model's input.** COMET joins the target and the source, in that order,
  into one input and cuts it at the encoder's limit: 512 tokens for XLM-R encoders, which all four
  checkpoints use. A longer pair is scored without the end of its source (read in COMET's
  `encoders/base.py` on GitHub, not run; to be checked against the pinned version). The step reads
  the limit from the loaded model.
  - `input_tokens`: the pair's length in the model's own tokens before any cut.
  - `input_truncated`: true when COMET cuts the pair. The step applies COMET's own test.
  - As built (2026-12-16, read in 2.2.7, not run): `input_tokens` is the tokens of both sides
    plus the special tokens around and between them (4 for XLM-R), and `input_truncated` is
    `input_tokens` above the limit, which is exactly when tokens are lost. COMET's own condition
    is true for one more length (a joined input of exactly 512 tokens), where its cut removes
    nothing; the step does not copy that. The cluster control checks the flag against the input
    COMET itself builds.
  - The report shows the share of truncated rows, in total, per corpus and per length band. No
    default filter drops them.

**`laser_similarity`**
- `laser-encoders` embeddings of both sides, cosine similarity.
- As built (2026-12-16): the model is LASER2 (one encoder for both languages; LASER3 has none for
  Japanese or Chinese). `laser_encoders` encodes one sentence per batch unless told otherwise
  (read in its source), so the step sets batches of 12,000 tokens, as LASER's own script does.
  LASER2 is a recurrent network without an input limit: no truncation column.

**`labse_similarity`**
- LaBSE embeddings of both sides with `sentence-transformers`, cosine similarity
  (`sentence-transformers/LaBSE`: 0.47B parameters, Apache 2.0, not gated; from the model's hub
  page).
- Its pipeline entry is like `cometkiwi22`'s, with the same input rows.
- **No default threshold.** Papers cut at 0.5 to 0.7 ([TeamJ24], [JPC24], [HWTSC21], [LaBSE22]) and
  one keeps 0.4 to 0.9 ([NTTSU24]); those are where to start reading the report.
- The model reads at most 256 tokens per side. `input_truncated` is true when either side is longer.
- JParaCrawl Chinese was already cut at 0.7 with this encoder, so its rows will score high (R7).

**Length statistics in the reports of the quality steps** (`comet_quality`, `laser_similarity`,
`labse_similarity`)

Quality models score longer segments lower and the test set is paragraphs (R6, R8), so these steps'
reports show the score against length. One shared function in the core report code does it for
all three. It reads the source and target lengths in characters and the length ratio from
`length_statistics` for the same rows; if that step has not run on them, the section is left out
with a note.

- **Score by length band**: a table by source length and one by target length. Per band: rows,
  share of rows, and the score's mean, median, 10th and 90th percentile. A chart of the median with
  the 10th to 90th percentile range per band.
  - The bands are a setting, `length_bands`, in characters. Default edges 10, 20, 40, 80, 160, 320
    (seven bands); the WMT25 test paragraphs have a median of 37 and a 90th percentile of 223.
- **Rank correlation** (Spearman) of the score with source length, target length and the length
  ratio: over all rows and per corpus. Corpora differ in both length and quality, so the overall
  number alone can mislead.
- **What a filter does to length**, when one ran: per band, the rows in and the share kept; the
  median and 90th percentile of source and target length for the input, kept and dropped rows.
- **Threshold table**: one more column, the median source length of the rows each threshold keeps.
- The report cannot say why long pairs score lower: the model's length penalty and worse alignment
  of long mined pairs look the same here. The check in section 9 can separate them.
- Lengths here are characters. The model's own token count is `input_tokens` (`comet_quality`).

**A step and its filters in the pipeline yaml:**

```yaml
- name: length_statistics
  type: length_statistics
  filters:
    basic:
      input: all
      keep:                                      # all must hold
        - {column: has_empty_side, equals: false}
        - {column: source_equals_target, equals: false}
        - {column: source_characters, drop_top_fraction: 0.10}   # example of a relative rule: outliers

- name: cometkiwi22
  type: comet_quality
  model: Unbabel/wmt22-cometkiwi-da
  batch_size: 64
  input: [length_statistics/basic, deduplicate/exact_pair, language_id/jpn_cmn]   # rows in all three
  slurm: {partition: gpu, gres: "gpu:a100:1", time: "12:00:00", mem_gb: 32, cpus: 4}
  array_tasks: 4                                 # the pending shards are split over this many tasks
  filters:
    upper_half:
      input: [length_statistics/basic, deduplicate/exact_pair, language_id/jpn_cmn]
      keep:
        - {column: score, drop_bottom_fraction: 0.50}
```

A condition may name another step's column as `<step>.<column>`.

### 5. Commands, resume, status

| Command | What it does |
|---|---|
| `ingest <yaml>` | section 3 |
| `compute <yaml> <step> [--rows <row list>] [--gres <type>]` | pass 1 of that step for the rows of its input that have no value; e.g. `compute <yaml> language_id`, `compute <yaml> xcomet_xxl --rows subsets/top300k` |
| `report <yaml> [--rows <row list>]` | section 7: writes `report/statistics.json` and what each step adds to its page (`sections.json`) |
| `serve <yaml> [--host <address>] [--port <number>]` | section 7: the report pages, one per step, served on the machine it is run on until it is stopped; not a job |
| `filter <yaml> <step> <filter name>` | pass 2: writes the row list of a configured filter |
| `export <yaml> <row list>` | section 8 |
| `status <yaml>` | per step: shards done / stale / failed / pending, rows computed, rows per second, projected hours left; per filter: rows kept, up to date or not |

- All are `bash dataset_preprocessing/launch.sh <command> ...`. `compute` submits one sbatch array per
  step: each task takes its share of the pending shards and works through them, writing a marker per
  shard. `ingest`, `filter`, `report` and `export` are single CPU jobs; `status` runs on the login node, and `serve` where the reports are looked at.
- **A launch is checked before anything is submitted** (`core/runner.py`, in the CPU environment):
  the step, filter and row lists exist, the pipeline is ingested, the step's environment is
  installed, no shard is stale. It then writes a **plan file**,
  `steps/<step>/logs/compute-<launch>.json`: the input, the step's settings and fingerprint, the code's
  commit, and the shards of each task. Every launch also saves the resolved `pipeline.yaml`.
- **The split over tasks**: the pending shards go out largest first (by rows to compute), each to
  the task with the fewest rows so far. There are never more tasks than pending shards.
- **A task works out again, when it runs, which rows of its shards have no value**
  (`core/worker.py`). So a requeued task, or the same plan run twice, computes nothing twice. It
  refuses to start if the step's checkpoint or precision in the yaml changed since the launch.
- **A shard that fails does not stop its task.** It gets a `.failed.json` marker (the error; the
  traceback is in the task's log), the task goes on with its next shard and ends with an error.
  `status` lists failed shards; the next `compute` holds them again, and a shard that is then written
  loses its marker.
- **`--rows a,b`** names several row lists: the rows that are in every one.
- **Resume is the same command.** Done shards are skipped, so after a crash, a time limit or a
  `scancel`, only the remaining shards are submitted. A requeued task redoes at most the shard it was on.
- `SAMPLE=1` addresses the sample (section 3); `DRYRUN=1` prints the sbatch command and writes
  nothing; `LIMIT_SHARDS=<n>` restricts a run to the first n pending shards (1: the pilot for a new
  step). `LOCAL=1` runs without Slurm, for tests and development: a `compute` in `LOCAL_WORKERS=<n>`
  processes with one log per task as under Slurm, the single jobs in the foreground.
- **A job is told what it works on by its command line**: the environment folder, the plan file,
  `--sample`. **It runs in the repo folder, which is the folder it is started in**: `launch.sh`
  starts it there (`sbatch --chdir`, or its own folder with `LOCAL=1`). sbatch runs a copy of
  `job.sh`, which therefore cannot find the repo from its own location. It does not read
  `HFMT_ROOT`: a shell profile that exports it for another checkout would make jobs run that
  checkout's code (seen in the sandbox, whose shell setup exports it in every new shell).
- **Stale shards**: `compute` refuses a step in which any shard is stale. `--rerun-stale`
  recomputes the stale shards that hold input rows, replacing their files; a worker never merges
  into a stale file.
- **What `status` counts**, per step against its `input:` in the yaml: a shard is *stale* (made by
  another fingerprint), else *failed* (its last attempt failed), else *pending* (an input row
  without a value), else *done*. Rows per second is per task, over the last write of every shard;
  the hours left assume the step's `array_tasks` tasks. When the step's input is a filter that has
  not been run, the rows cannot be counted and it says so. A filter is *out of date* when an input
  row list changed after it ran (their digests are in `filter.yaml`), when its input or parameters
  in the yaml changed, or when a step whose columns it read has another checkpoint or precision now.
- **Planning and `status` take seconds.** Row lists are sorted, so whether a shard's rows are in a
  list is a binary search: 10 ms for a 250,000-row shard against a list of 24 million made-up keys
  (numpy's `isin` took 12 s for the same, 22 minutes over 110 shards). `status` on 2 million made-up
  rows with two steps takes 0.2 s. Not yet measured on the full data (group J).
- **One step is launched at a time**, in parallel over its shards. The tasks of one launch work on
  different shards, so they never write the same file.
- **Whether a job uses a GPU is said once, by the step's `slurm.gres` in the yaml.** A task whose
  launch asked for a GPU waits for it to be usable first, for the reason `egs/job.sh` does (tasks
  that start together race for GPUs in exclusive-process mode). The wait is in `core/worker.py`,
  which reads the launch's `gres` from the plan file; under Slurm only, up to six tries 30 s apart,
  each in a process of its own. `job.sh` is not told, and a step type declares nothing about it.
- **The GPU type is the step's `slurm.gres`, and `--gres gpu:l40s:1` changes it for one launch.**
  `bash tools/gpu_free.sh a100 l40s v100` shows which type is free. A step may be started on one
  type and finished on another: shards already done are skipped. `array_tasks` is at most 4, the
  per-user GPU limit.

### 6. Where it runs

- **The cluster runs everything on the data**: ingest, all steps, filters, reports and exports. CPU
  steps are sbatch arrays on the `cpu` partition; the GPU steps on `gpu`.
- **A new step starts small.** `SAMPLE=1` gives a 0.1 % pipeline in its own work folder, which a
  CPU step finishes in seconds. A GPU step runs one pilot shard first (`LIMIT_SHARDS=1`): it shows
  that the environment and the model load, and gives rows per second for the projection in `status`.

```bash
# dataset_preprocessing/local_setting.sh (untracked, one per machine):
#   export HFMT_PREPROCESS_RAW_DIR=/path/to/train-parts
#   export HFMT_PREPROCESS_WORK_DIR=/path/to/preprocess_work
#   export HFMT_PREPROCESS_HELDOUT_DIR=/path/to/wmt25/mtdata      # holds wmt24pp/ and wmt_devsets/
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml
SAMPLE=1 bash dataset_preprocessing/launch.sh ingest  $pipeline
SAMPLE=1 bash dataset_preprocessing/launch.sh compute $pipeline length_statistics
SAMPLE=1 bash dataset_preprocessing/launch.sh report  $pipeline
bash dataset_preprocessing/launch.sh ingest  $pipeline                                # then the full data
LIMIT_SHARDS=1 bash dataset_preprocessing/launch.sh compute $pipeline cometkiwi22     # a GPU pilot
```

- **Without Slurm (`LOCAL=1`)**: the tests, the end-to-end run with the `fake_score` step, and the
  CPU steps on the sample while they are being written. This is Claude's sandbox, which sees the
  repo folder and the raw data at `data/train-parts` and has no GPU. Nothing there is a result.
- `data/` goes into `.gitignore` first (the raw data lives under it in the repo folder), and so do
  the `env/` folders under `dataset_preprocessing/`.

### 7. The report: a page per step, served from all rows

The report has two parts (decided with the developer on 2026-12-15, after a page with a sample of
the rows inside it had been built and used: it could only estimate what several conditions keep,
and showed rows only from its sample).

**The report job**, on the cluster: `launch.sh report <pipeline yaml> [--rows <row list>]` writes
into `<work folder>/report/`:
- `statistics.json`, numbers only: rows per corpus, and per column its quantiles and mean or its
  value counts, with a threshold table per numeric column (for the fractions 0.01 to 0.90, what
  `drop_bottom_fraction` and `drop_top_fraction` would resolve to and keep, in total and per corpus,
  by the filter's own rule);
- `sections.json`: what each step adds through `report_sections`, as HTML with its charts inside
  (and the charts as files under `figures/`). This is where a step's own statistics go: the
  pairs that datasets share of `deduplicate`, the length statistics of the quality steps (section 4). They
  may take minutes and do not change with the filters that are tried, so the job makes them once.

**The report server**, where the reports are looked at: `launch.sh serve <pipeline yaml>` starts a
small FastAPI server on this machine (http://127.0.0.1:8000/ unless `--host` or `--port` say
otherwise) on the work folder that is there: the cluster's, pulled with `sync.sh`, which now
brings the shard text too. It is not a job and never runs on the cluster. It serves an index of the
steps and **one page per step**, `/step/<step>`.

- **A step's page** holds the step's columns, the columns of other steps that its configured
  filters use, and, when asked for ("with the columns of"), all columns of one other step. So a
  new step, or a new column of a step, gets its controls and charts without any page code, and
  the cost of a change grows with the columns of one page, not of the pipeline.
- **The rows a page is about** are those of a row list: `all`, or the input of the step's filters
  when they all have the same one and it exists. A list on the page switches to any row list
  that exists. This is how the page of a later step shows only the rows the earlier filters kept.
- **Every number is counted on all of those rows.** The step's columns are read into memory when
  its page is first opened and stay there. Nothing is sampled and nothing is estimated.
- **Controls.** One per column: two sliders (at least, at most) for a number, a choice for a flag,
  tick boxes for a label. A number's sliders run over the range its chart shows, not to its
  largest value, so an outlier does not take up the slider: every whole number of the range, or
  round values (steps of 1, 2 or 5 times a power of ten) about as fine as the chart's fine bins.
  The thresholds that are set are stops too, also beyond the range. Each slider has one more
  position at its end, "any": no condition. The number in view has the same two sliders again,
  wide, under its chart and lined up with its bars (2026-12-15, the developer's review: more
  room for fine settings).
- **It opens with the step's configured filters set.** All of them together by default; a list
  lets one filter, or no condition, be chosen. A relative condition is shown as the threshold it
  resolves to on the page's rows, by the filter's own rule. What the page cannot show of a filter
  (a step that filters in its own way) is named next to the list.
- **Datasets can be selected**: one tick box per corpus, all ticked on opening, with buttons for
  all and none. Everything on the page is then about the selected datasets.
- **The conditions act on each other.** A column's chart shows the rows that the conditions on the
  *other* columns keep. Every column's box holds a small chart of this kind, redrawn on every
  change, and says what its condition keeps alone and what it cuts of the rows the others keep.
- **The large chart** is of the column that was clicked or whose control was moved last. Each bar
  is drawn three times: as tall as all its rows (pale), as tall as the rows the other conditions
  keep (grey: the column's own condition cuts this part), and as tall as the rows all conditions
  keep (blue). All three counts are exact. The thresholds are drawn and the height can be made
  logarithmic. With the pointer on a bar, a box shows its range, its counts and four rows of the
  bar (the same four every time). Above the chart: the column's quantiles among the rows the other
  conditions keep (smallest, 1 %, ..., median, ..., largest, mean), or the count of every value.
  Drawn by the page's own code.
- **Outliers do not squeeze a chart, and it zooms as the rows shrink** (the developer's review of
  the first served page, 2026-12-15: length and ratio charts were "seriously warped by extreme
  outliers"). A number's chart covers the central 98 % of the rows the conditions on the other
  columns keep, in up to 60 bars of the same width; a bar at each end holds everything below and
  above, labelled with where it starts (`< 2.5`, `> 247.5`) and its count. When other conditions
  leave a narrower range, the chart covers that range. A bar at an end that is taller than the
  tallest bar of the range is cut at that height and carries its count. The range follows the
  other conditions, not the column's own, so dragging a column's slider does not move its chart.
  How: every row is put once into one of about 4,000 fine bins of equal width (whole numbers: the
  same count of values each), covering all but the 0.01 % most extreme values at each end, plus a
  bin below and one above; the bars of a state are made of whole fine bins.
- **Rows.** A table of the rows that are cut, each with the conditions that cut it; or the rows
  that only the column of the chart cuts; or the rows that are kept. It is a standard table: a
  click on a heading sorts by that column (a second click turns the order round; "row" is the
  rows' own order), and a pager on both sides goes through all of them, 25 to 200 a page, to any
  page by its number. It starts sorted by the column of the chart, and a change of a condition, a
  dataset or the column of the chart goes back to its first page. It shows the column of the
  chart, the sorted one and those with a condition, or all.
- **Settings.** The conditions as `keep:` lines, to paste into a filter of the pipeline yaml.
- **What the step added** (`sections.json` of the report job) is shown at the end of its page.

**How it answers** (`core/report_engine.py`).
- Conditions are applied with `filtering.passes_condition`, the function the pipeline's filter
  uses; a row without a value in a column that has a condition is dropped (as `missing: drop`), a
  value that is not a number fails. Tests compare the rows the engine keeps with those the
  pipeline's filter writes, and feed the page's `keep:` lines back into a real filter.
- What does not depend on the conditions is counted once per row list: the rows of every fine bin
  of every column, per corpus. A change of a condition then only looks at the rows that are cut:
  what the others keep of a column's fine bins is all their rows minus the cut rows that another
  column cuts; what all keep, minus every cut row. The bars are then made from the fine bins.
- A page of rows near the start (up to row 20,000) is found without sorting all rows; a page
  further in sorts them all once, and the order is kept for the next pages of the same state.
- The last few states are kept, so the rows, a bar's rows and the quantiles of a state the page
  just asked about need no second pass.
- The text of a row is read from the shard files by position: the start of every line of a shard
  file is found when a row of that shard is first asked for. A work folder pulled without the
  shard text still gives every number; the page says that rows are listed without text.

**Measured on all 27,415,580 rows of `length_statistics`** (sandbox, 14 cores, 2026-12-15):
- reading the 11 columns when the page is first opened: 6 s; about 3 GB of memory while the page
  is loaded, 7 GB at the peak of loading;
- one change of a control, counted on all rows: 0.02 s with the `basic` filter, 0.06 s with three
  conditions that cut 7 % of the rows, 0.11 s with six conditions and half the datasets;
  with the fine bins and three counts per bar: 0.01 s with `basic`, 0.35 s when a condition cuts
  half the rows (a source of at most 20 characters);
- a page of 50 cut rows with their text: 0.03 to 0.1 s; a page 20 million rows into the 27 million
  kept rows: 1.9 s the first time (all are sorted), 0.01 s for the next page; four rows of a bar:
  0.2 s; quantiles of 26 million values: 0.5 s;
- the charts on all rows with `basic`: source length 2.5 to 247.5 in 49 bars of 5 characters, with
  203,613 rows below and 270,271 above; length ratio 0.33 to 3.83 in 58 bars, 270,921 below and
  266,089 above. With a source of at most 20 characters, the target length zooms to 1.5 to 32.5
  in 31 bars of one character;
- the counts equal those made with numpy on all rows: `basic` keeps 27,161,053; with a ratio of at
  most 3 and at least 5 source characters, 25,511,052 (the sampled page had estimated 25,534,691);
- the report job: 16 s.

**Checked without a browser**: the engine against hand-computed values and the pipeline's filter;
the server over HTTP; the page's script run with node against a running server, with stand-ins for
the browser's elements (controls moved, datasets ticked, a column clicked, the pointer on a bar).
Its appearance has not been seen by Claude.

**Limits.**
- Relative conditions are not set by the sliders; each box shows what share of the rows its
  condition cuts at each end, which is the fraction to write.
- (Changed on 2026-12-17: the other step's columns on request are removed, and the rows box offers
  only the step's input and its filters' inputs. What follows describes the page before that.)
- A page holds one step's columns, plus one other step's when asked. More than two steps at once
  need `load_table` in a notebook (below) or a change here.
- A step's columns are read once, when a page first shows them, and stay in memory for every page
  (changed on 2026-12-16: before, each combination of a step and "with the columns of" read its
  own copy, and only two were kept). Memory grows with the steps that have been looked at. The
  shards of a table are read side by side.
- The server has no login. It answers this machine only by default; `--host` exists for a
  container whose port is published to its host, and says so when it is used.
- `filter.yaml` records a digest of each input row list and the fingerprint of every step whose
  columns the filter read, which is how `status` tells that an input changed after the filter ran
  or that a column was recomputed with another checkpoint.

**For analysis outside the pipeline:**
- `core.store.load_table(pipeline, columns=[...], rows=...)` returns one table with the named columns
  from any steps, plus `file_id`, `line` and the corpus name, for use in a script or notebook.

### 8. Export (was "Subsets")

**As built on 2026-12-21, in place of the subset recipe below.**
`bash dataset_preprocessing/launch.sh export <pipeline yaml> <row list>`: one CPU job, or `LOCAL=1`.
It writes the rows of one row list (`<step>/<filter name>`, or `all`) as training files into
`exports/<step>.<filter name>/`: `<step>.<filter name>.jpn` and `.zho` (text unchanged, in the
order of the ingest, the format of the raw parts) and `export.yaml` (the row list and its digest,
the rows per corpus, the files' checksums; written last). It is used for training by listing the
two files as `data.train` in a dataset yaml (absolute paths).

- **No recipe and no settings.** A training set is a filter's row list; a smaller or different one
  is another filter. Sorting, a pool, taking N rows and a seed are not built.
- **An export is not a row list of its own**: its filter is. `subsets/<name>` is no longer a
  row-list name, and `--rows` takes `all` or `<step>/<filter name>`.
- **No report of its own.** The report page of the filter's step opens on that row list;
  `export.yaml` holds the rows per corpus.
- **Refused while a filter in the row list's chain of inputs is not up to date**, since the files
  would hold other rows than the pipeline yaml describes. `status` lists every export and says
  whether its row list changed after it was written.
- **A carriage return inside a row stops the export.** Training reads the files with
  `datasets.load_dataset("text")`, which ends a line at a carriage return too (read in the source
  of `datasets` 4.8 to 5.2, not run). The raw files hold none ("Starting point"), so this is a
  safeguard, not a fix.

What the first design held, kept for the reasons behind it: subsets at several sizes (10k, 100k
and 1M from the same pool), because published LLM fine-tuning uses anything from 10K to 10M pairs
and more mined data has made results worse (`evidence.md` 3.6); the first training comparison
includes the base model without fine-tuning; and lengths compared with the test set's (WMT25 ja→zh
paragraphs: median 37 characters, 90th percentile 223; `evidence.md` A4), because quality models
score longer segments lower.

### 9. Checking the quality models against published human annotations

**Not built.** Dropped on 2026-12-21: no tool, pipeline yaml or test of this section exists. The
thresholds on the model scores were chosen on the report pages instead. The design is kept below
in case the check is wanted later.

Published results do not show that the larger models rank ja→zh better than `cometkiwi22` (R6).
This check measures it before GPU time goes into them. **Nobody here reads any text**: for the
WMT24 evaluation, trained annotators already marked the errors in each system's ja→zh output,
and that file is public. We score the same translations with our models and count how often a model
agrees with the annotators about which of two translations is better. The result is a table of
numbers.

- **Data**: the WMT24 ja→zh human error annotations, `generalMT2024/mqm_generalMT2024_jazh.tsv` in
  `github.com/google/wmt-mqm-human-evaluation`. Measured from the file: 560 source segments from 197
  documents, each translated by 14 systems and the human reference, so 8,400 translations with one
  annotator each. Half of them have no error marked. Source segments have a median of 95 characters
  and a maximum of 531, so they are longer than most of our rows.
- **`tools/prepare_wmt24_annotations.py`** writes a raw folder: one line-aligned file pair (source,
  translation; the error-span markers removed) and `human_scores.tsv` with one row per line: system,
  document, segment and the human score. The score is the sum of the error weights the data's README
  gives: minor 1, major 5, minor punctuation 0.1, non-translation 25.
- **`conf/wmt24_jpn-zho_annotations.yaml`** is a second pipeline over that folder with the quality
  steps only, each with `input: all`. Ingest and `compute` are the usual commands; it is one shard.
- **`tools/quality_model_check.py <that yaml>`** reads the scores with `load_table` and writes, per
  model, to `quality_model_check.md` and `.json` in that pipeline's work folder:
  - **Pairwise accuracy**: over pairs of translations of one source segment whose human scores
    differ, how often the model puts them in the human order. 0.5 is chance.
  - The same per length band of the source.
  - **The length penalty alone**: among translations with no error, the mean score per length band
    and its rank correlation with length. The human score is equal there, so a falling score is the
    model's doing.
- **When**: as soon as the COMET environment works and before any full GPU run (build item 8).
  Rerunning it after a new model is added only scores that model's column.
- **How it is used**: the developer reads it before launching the larger models. A model that does not
  order better than `cometkiwi22` is a poor use of shortlist GPU time; whether to run it anyway
  (the request names xCOMET) is the developer's call.
- **Limits**:
  - These are outputs of strong MT systems, so the check is about telling good from slightly worse.
    It says little about catching misaligned mined pairs.
  - The accuracy is not the one in [WMT24Metrics] Table 13, which handles ties differently; compare
    our models with each other, not with that table.
- The data is public and not part of the proprietary dataset. The outputs are numbers only.

### 10. Confidentiality

No W&B anywhere in this directory. The report pages show rows of the data, any of them. They are
served, not written: the server answers the machine it runs on only (unless `--host` is given),
loads nothing from outside and writes no row to its output. The work folder it reads, and its copy
pulled from the cluster (`dataset_preprocessing_output/`, now with the shard text), stay outside
version control and are never uploaded anywhere. `statistics.json` and `status` hold counts and
distributions only; `sections.json` may hold sample rows that a step put into its section
(`report.sample_rows` per group; 0 for none). Logs print no rows. Tests use made-up sentences.

## Build order

Code is written and tested in the sandbox (made-up sentences, the `fake_score` step, the sample for
CPU steps). Every run on the data is on the cluster, and the developer reads each step's report
before the next step is launched.

1. `.gitignore` entries. Core: config, row ids and row lists, store, the step interface with the
   default filter and default report, runner, worker, `launch.sh`/`job.sh`/`install.sh`, and a
   `fake_score` test step in its own directory. Includes "computed once" (run twice with a larger
   input: only the new rows are computed).
2. Ingest with file ids and sampling; `length_statistics` with its junk-rule columns: compute,
   report, filter.
3. `deduplicate`: the earlier-copies columns, the held-out flags, its filter and its report table.
4. `language_id` with GlotLID and the character columns.
5. `subset`. The three CPU steps now run end to end on a sample. (Built last, on 2026-12-21, as
   `export`: section 8.)
6. On the cluster: the CPU environment is installed; each CPU step runs on the sample, then on all
   27.4M rows, one step at a time. Their reports give the duplicate rates, the language-id results
   and what happens to the title corpora, and their filter parameters are fixed from them.
7. `comet_quality`, with the length statistics in its report and the truncation columns:
   environment, then a pilot shard of `cometkiwi22` on one GPU.
8. (Not built.) The check against published annotations (section 9), before any full GPU run: prepare the WMT24
   pipeline and score it with all four COMET checkpoints. It is minutes of GPU time, and it is also
   the first load of the larger models (whether `XCOMET-XXL` fits on the card, R2).
9. `cometkiwi22` on the rows kept by the CPU steps' filters.
10. `laser_similarity`: environment, pilot shard, its scores added to the check, then the same rows.
    If its environment cannot be made to work, the step is dropped; nothing else depends on it.
11. `labse_similarity`: environment, pilot shard, its scores added to the check, then the same rows.
12. The larger models, on the rows chosen from the earlier reports and the check. One-sided
    de-duplication by score becomes usable once a quality score exists.
13. README; `decisions.md` entry once the design has held up on the full data.

The report of section 7 (a page per step with sliders, charts and the configured filters already
set, served from all rows) replaced the written per-step reports after item 2, on 2026-12-15, so
that every later step gets its page from its first run.

## Left for later

Not in the first build. Each can be added without changing what is already computed.

- A filter condition on the dataset (todo W): `{column: corpus, in | not_in: [...]}`, which the
  page's dataset tick boxes would print as a `keep:` line. Thresholds per dataset only if needed.
  As built (2026-12-17): leaving datasets out is the step `dataset_selection` instead (a `dataset`
  column and the filter setting `exclude_file_ids`; no core change). It is the first step:
  `dataset_selection/selected` is the input of `deduplicate` and of `deduplicate/exact_pair`, and
  `deduplicate` counts copies among its input rows, no longer among all ingested rows. After a
  change of the selection `deduplicate` is computed again from nothing; it stops when its stored
  counts were made among other rows. The condition in every filter is not built.
  The same day the yaml's `deduplicate` filter became `strict` in place of `exact_pair`: loose
  text, the pair and each side on its own, and the loose held-out comparison. This is the
  one-sided `loose` variant that §4 kept as an option; it keeps 17,058,332 of the 24,158,447 selected rows (70.6 %).
- On the report pages: relative conditions set by a control (the server could resolve them on
  all rows), more than one other step's columns on a page, and typing a threshold that is not a
  slider stop.
- A cross-step report: the funnel of rows through a list of filters, rank agreement between score
  columns, and composition against the full data. Useful once two quality scores exist.
- A command writing every step's columns to one Parquet file (not the `export` of section 8);
  `load_table` covers it.
- Training sets: a random sample of a pool, a per-corpus cap, sorting by several columns (mean of their percentile ranks), and
  ranking within length bands if the quality reports show a length penalty (`evidence.md` 3.4).
- `language_id`: the summed probability of the Chinese varieties and the expected-script share
  (I4, I7).
- `length_statistics`: a character-overlap column for near-identical sides (I6).
- Near-duplicate matching as its own step (`evidence.md` A5).
- Paragraph-level pairs: joining consecutive lines of the corpora that are in document order. The
  test set is paragraphs, and row ids keep the line order that this would need.
- Converting Traditional targets to Simplified when an export is written, which five papers do
  (`evidence.md` A1). It would be the first exception to "text is never rewritten".

**Candidates from the research survey** (`evidence.md` section 4). N1 to N4 are now in the design:
`labse_similarity`, the junk-rule columns, the check against published annotations (designed, not
built), and the truncation columns. The others:

- Later, if the reports call for them: MetricX-24-QE as a quality step (N5), a near-copy overlap
  column (N6), a source-difficulty score (N7), keeping only rows where the reference beats the base
  model's own translation (N8), a second language identifier that must agree (N10).
- A practice, not code: read 100 sample rows per corpus by hand once the first reports exist (N9).

## Risks

- **R1. Environments. Settled: the four environments are installed and every step has run on the
  cluster. The installs of 2026-12-17 showed what metadata does not (an install that stopped half
  way, a pyarrow that refuses numpy 1, a package importing a module it does not declare); the fixes
  are in the `environment.yaml` files, and the checks to run before a launch are in the README
  ("Install"). The first text (verified from metadata, not yet installed; the three `environment.yaml`
  files of the model steps were written on 2026-12-16 with torch 2.10.0, as the `hfmt` environment
  has it, and each step's README lists what to check after its first install).** COMET conflicts with the `hfmt`
  env. LASER's fairseq dependency is from 2022 and may not import on the Python the other tools want
  (suspected). `fasttext` needs a compiler; `fasttext-turbo` has prebuilt wheels according to
  GlotLID's model card (not yet tried). LaBSE needs only `sentence-transformers` and torch; nothing
  is known against it, and it is not installed yet. Mitigation: one environment per GPU step, so a
  problem in one cannot block another; each step's phase begins with its install. LASER is an
  initial pass, not a requirement: if its environment cannot be made to work, the step is dropped.
- **R2. GPU cost. Measured: "As built" has the rows per second of every step.** `xcomet_xxl`, the
  slowest, scored the 1,920,792 rows of `language_id/jpn_cmn` at 140 rows per second per task, and
  it loaded and ran in half precision; the memory it used was not recorded. The first text: wall-clock hours = rows ÷ (GPUs × rows per second per GPU) ÷ 3600.
  For 20M rows on 4 GPUs: 14 h at 100 rows/s per GPU, 4.6 h at 300, 1.4 h at 1000. I have no
  measurement for CometKiwi-22 or xCOMET on these cards, and the three GPU types will differ: the
  pilot shard measures it and `status` projects the rest before each full launch. A task that
  reaches the 4-day limit is continued with the same command. This also sets how many rows the larger models can
  be given. `XCOMET-XXL` holds 10.7B parameters, about 43 GB in 32-bit floats and about 21 GB in half
  precision (the default). In half precision the weights fit on a 40 GB a100 and on an l40s (48 GB
  by its specification); how much room is left for batches is seen in the check of section 9, which
  loads it first. The V100s' memory was not collected, so the larger models are not planned on them.
- **R3. Gated checkpoints.** CometKiwi and xCOMET need their licences accepted on the Hugging Face
  account and a token available to the job; the developer handles this before build item 7.
  CometKiwi's licence is CC BY-NC-SA 4.0 (non-commercial). GlotLID and LaBSE are not gated.
- **R4. Japanese vs Chinese is the hard case for language id.** The two share Han characters. Titles
  and entity names (11 % of rows) are often written identically in both, so an all-Han source is
  common there and neither side can be told apart. GlotLID v4 was trained partly on short spans, which
  should help on short text but cannot resolve strings that are valid in both languages. Its
  `cmn_Hani` label also takes in text of other Chinese varieties (precision 0.67 on the authors' test
  split), so the label alone does not show that a target is Mandarin. How a reference-free COMET score
  treats an untranslated copy is not settled for this pair: [UvA24] cites work finding such models
  weak at detecting copies, and [WMT25F] measured clearly lower scores for them with CometKiwi-XL
  across their pairs (0.23 against 0.55 for the reference). Identical sides are filtered out by the
  CPU steps either way, and the pilot shard measures it for ja-zh (I9 under `language_id`).
- **R5. De-duplication policy changes the data more than any model step.** The default (exact pair)
  follows common practice and leaves copies that differ only in spacing, character width, case or
  punctuation. Measured: exact removes 2.5 % of rows, normalised 3.1 %, loose 9.5 %, and one-sided
  matching 22.3 % (source) or 18.6 % (target), up to 66 % of a corpus. The loose level can also merge
  rows that are not copies. Published support (`evidence.md` 3.2): ignoring punctuation and digits
  beat exact matching in 89 % of one study's experiments ([FE25]), and removing one-sided repeats
  raised BLEU with less than half the data in another ([ST23]); both are low-resource NMT, and exact
  de-duplication itself is never ablated.
- **R6. The quality models are weak on this pair, and the ladder is not shown to climb.**
  (`evidence.md` 3.4.)
  - None was trained on ja-zh; every CometKiwi-22 training pair includes English ([Kiwi22]).
  - On WMT24 ja→zh, segment-level accuracy was 0.490 for CometKiwi-22, 0.494 for CometKiwi-XXL and
    0.463 for xCOMET-QE, against 0.481 for a baseline that never sees the source; MetricX-24-QE
    reached 0.522 ([WMT24Metrics]). That is MT output, not mined pairs, where errors are grosser.
  - They score longer segments lower ([Length26]), and target and source share one 512-token input,
    so a long pair is scored without the end of its source (`input_truncated` marks those rows).
  - They keep wrong-language pairs and copies ([Peter23], [Zouhar24]); the CPU steps remove those first.
  - Mitigation: scores are used for relative cuts, and the quality steps' reports show the score
    by length band (section 4); section 9
    checks each model on the ja→zh annotations before the larger models are paid for (not built); a
    training set is judged by a training run, not by its mean score.
- **R7. LASER is partly circular and cosine is the weak form.** Half the rows were selected by LASER
  margin scores in the first place, so LASER is one more column, not a condition for running any other step. In
  mining, plain cosine was far behind the margin score ([Margin19]), and LASER flagged only 14 to
  15 % of untranslated copies ([Herold22]). The ja-zh papers filter with LaBSE, so `labse_similarity`
  runs next to it. LaBSE is circular in its own way: JParaCrawl Chinese (17 % of rows) was already
  cut at 0.7 with it, and no paper compares the two encoders as filters.
- **R8. Selecting the top rows by a quality score shifts the data.** Top-scoring rows tend to be short
  and generic: learned quality metrics "tend to favor shorter translations" ([Length26]). The test
  set is paragraphs, and the current training pairs are already short against the dev segments
  (`analysis/2026-11-25_wmt25_ja-zh/summary.md`). Mitigation: the quality steps' reports show what
  each cut does to length before a training set is exported (section 4), and `export.yaml` holds the
  rows per corpus. A random sample of a pool and a per-corpus cap are not built ("Left for later").
- **R9. A sample is not the full data.** A 0.1 % sample has almost no repeated pairs, so it tests that
  de-duplication runs, not how much it removes. The full run of the CPU steps gives the real rates (the counts
  in section 4 were measured ahead of it). Settled: the rates of the full run are in "As built".
- **R10. Mixed coverage of score columns.** Because any model can be run on any rows, a score column
  can cover an irregular set of rows. Sorting, ranking or de-duplicating by a column only makes sense
  over rows that all have it: filters that use a column stop on rows without a value unless
  told to drop them (`missing: drop`), and every report prints the coverage.
- **R11. Slurm details.** Tasks starting together race for GPUs (wait loop); a time limit mid-shard
  loses that shard's work; the a100s can all be busy, so a launch may wait in the queue or be moved
  to another type with `--gres`. Scores from different GPU types can differ in the last digits. One step is launched at a time. Launching the same step a
  second time while its first jobs still run wastes work: each can overwrite rows the other added to
  a shard, and those rows are computed again on the next run. No file is ever left half-written.
- **R12. Raw data is another user's folder on the cluster.** If files change after ingest, row ids
  point at different text. The manifest records size, mtime and line count, and the shards are a
  private copy.
- **R13. Disk.** Shard text is a second copy of the raw data (4.5 GB); columns and row lists are small,
  against over 600 GB free.
  The three torch environments are several GB each.
- **R14. Relative filters depend on their input.** "Drop the 10 % longest" gives a different length
  limit on a different row list, and on the sample against the full data. The resolved value is stored
  with the filter's output and shown in its report, and a filter is marked out of date when its input
  changes.
- **R15. The report pages show text.** Any row can be read through the server, which has no
  login. It answers the machine it runs on only by default; with `--host` it answers whoever can
  reach that address, and says so. It is run where the reports are looked at, not on a shared node.
- **R16. Environments inside the repo folder.** They are large (the CPU one is 545 MB; each GPU
  one several GB, estimated) and must be ignored by git. There is no setting to move them; under a
  home quota an `env/` folder can be a symbolic link.
- **R17. Traditional Chinese targets.** At least 3.7 % of target lines are Traditional and the true
  share is higher, mostly in ccmatrix, wikimatrix and bible_uedin (A3); the task's target is
  Simplified (A4). With `include_traditional: false` (the default) those rows are dropped, which
  costs at least 1.0M rows; the report gives the real number per corpus. What remains:
  - short lines made only of shared characters cannot be told apart and are kept;
  - the label is as good as the character tables, which are not chosen yet;
  - with `true`, a model trained on these rows may output Traditional characters, which
    character-based metrics count as errors. The size of that effect is untested here.
  - (Dropped on 2026-12-21, not run.) Check on the cluster, counts only, for an existing run's `test0.pred.trg`: whether today's models
    already write Traditional. `grep -c -E '這|們|說|對|麼|沒' <file>` against
    `grep -c -E '这|们|说|对|么|没' <file>`.

- **R18. Fine-tuning on mined bitext may not beat the base model, however well it is filtered.**
  Filtered web data scored below no fine-tuning in [ALMA24]; fine-tuning Qwen3-14B on ja-zh bitext
  lowered xCOMET from 73.55 to 70.20 in [NTTSU25]; quality filtering was "not very helpful" for a
  strong model and sentence-level data no help in [CommandA25]; [UvA24] saw no clear gain from
  refining the fine-tuning set. Against that, [Marco25] fine-tuned on 10M cleaned pairs per
  direction and ranked near the top. None of these isolates the filtering on ja-zh. Mitigation:
  training sets at several sizes (the `roughly_...` filters of `xcomet_xxl`), a no-fine-tuning
  control, and reading the results per training set.

## Tests

Without torch, standalone scripts that also run under pytest (sandbox or login node):
- config: unknown key, missing env variable, `SAMPLE=1` naming, fingerprint changes when and only when what
  produces a value changes;
- rows: row lists round-trip, intersection, the same ids in a sample and in the full ingest;
- store: atomic write, markers, stale detection, a misaligned file is refused;
- ingest: `zho_CN` and `zho-jpn` file names, an unlisted file refused, unequal line counts refused,
  empty file skipped, a carriage return inside a line keeps the alignment, sampling picks the same
  lines on both sides and the same lines for the same seed;
- runner and worker: pending units for an input, the split over array tasks, the `DRYRUN=1` sbatch
  command, `--gres` replacing the step's GPU type, `LIMIT_SHARDS`, a missing environment refused, a
  stale step refused and then recomputed, a failed shard marked while the others go on, and
  `status` (shard counts, rows, speed, filters out of date, a touched raw file);
- default filter: each condition, and the relative ones against a hand-computed quantile;
- report statistics and chart pictures: quantiles, value counts and threshold tables against
  hand-computed numbers; named axes and written-out numbers;
- length statistics of the quality steps: bands, per-band statistics and Spearman against
  hand-computed values on a made-up table (`fake_score`), kept share per band, and the section left
  out when the lengths are missing;
- each step directory's `test_step.py`: `length_statistics` columns, with the junk-rule columns on
  made-up lines (full-width digits, a number in kanji on one side, corner brackets, a repeated
  character); `deduplicate` hashes, `match`,
  `text`, `keep_per_group`, `rank_by`, a missing score, held-out matches on either side; `language_id` character counts,
  `target_script` on made-up Simplified, Traditional, mixed and shared-character lines, and
  `include_traditional` on and off;
- export: the files hold the text of the row list's rows in ingest order, the record and its
  checksums, a rerun gives the same files, a carriage return stops it, it is refused while a filter
  of its chain is out of date, `status` lists it, and `launch.sh export` with `LOCAL=1` and `DRYRUN=1`;
- `dataset_selection`: the column, `exclude_file_ids` alone and with a condition, wrong file ids;
  `deduplicate` on a selection: copies counted among the selected datasets, a changed selection
  stops the launch;
- end to end through `launch.sh` with `LOCAL=1` and the `fake_score` step: every stored value is
  compared with the value worked out from the row id alone; a run killed after some shards and
  rerun computes only the missing shards; the sample has its own work folder; no log holds text;
- computed once: a second run with a larger input computes only rows without a value (the fake step
  counts its calls), and a changed checkpoint is reported as stale;
- the report: the job's numbers and sections; the engine against hand-computed values on the
  made-up rows (what a page holds, the configured filters as conditions, datasets, what the other
  columns show under a condition, rows sorted either way, the rows of a bar, quantiles, rows
  without a value, text read by position) and against the pipeline's own filter (the kept rows,
  and the `keep:` lines fed back into a real filter); the server over HTTP (its answers equal the
  engine's, what it refuses, `launch.sh serve`); the page's script run with node against a
  running server, with stand-ins for the browser's elements; text is escaped; nothing is loaded
  from outside;
- (not built) the check against published annotations: the prepare script on a made-up annotation
  file (weights, markers removed, one line per translation), and pairwise accuracy against a
  hand-computed value.

Each model step, on a cluster pilot shard:
- the environment installs and the model loads;
- `input_truncated` is true for a made-up pair longer than the model's input and false for a short
  one;
- rows per second, memory, score distribution;
- a control with made-up sentences: correct pairs must score above deliberately mismatched ones, and
  for language id, made-up Japanese and Chinese lines must get `jpn_Jpan` and `cmn_Hani`.

## Docs

- `dataset_preprocessing/README.md`: install, the models, the commands in order, the steps, how to
  write a filter, the export and how to train on it, the report pages, how to add a step.
- A short `README.md` in each step directory: install, use, its columns, filters, report and limits.
- `decisions.md`: one entry (2026-12-21) now that the design has held up on the full data.
- `CLAUDE.md`: no change unless asked.

## Defaults

Chosen by Claude and confirmed by the developer (2026-12-09); any can be changed later: shard size
250,000; 64-bit hashes; the file order in section 3; Parquet for columns and row lists; line numbers
counted from 1; reports as one HTML file with embedded charts; `include_traditional: false`; OpenCC's
character tables for the Chinese script; `HFMT_PREPROCESS_HELDOUT_DIR` for the dev and test files;
the report's `length_bands`; the definitions of the junk-rule columns; the `input_truncated` column
on `labse_similarity` as well as on `comet_quality`; pairwise accuracy as the measure in section 9 (not built).
