# 17_dataset_preprocessing — todo

Generated from `plan.md` (state of 2026-12-09: design agreed, defaults confirmed). Section numbers
(§) and risks (R) refer to the plan. Groups are ordered by dependency:

- A to E build the core and can only be done in that order;
- F, G, H (the CPU steps) each need A to E; I (subsets) needs one of them;
- J runs the CPU steps on the cluster: J1 (ingest and `length_statistics`) needs A to F, J2 needs G to I;
  K (COMET) needs J's row lists for its full run only;
- L (the check) needs K's environment; M needs K and L; N and O need E and add to L; P needs M to O;
- R and S (the report page with its filter controls) need A to F; every later step shows up in it
  without more work;
- Q (docs) closes the feature.

**State of 2026-12-21: A to W are closed; what is left is in group X, at the end.** On that date the
developer confirmed that every step works on the cluster and that the report pages give filters
that are useful. The items that were open then carry the date:
- `(2026-12-21)` alone: closed on that confirmation, not on a check recorded here;
- `(2026-12-21, dropped)`, `outdated`, `superseded by W2`, `not recorded`, `optional, not done`,
  `left as it is`: closed without being done, for the reason the tag gives;
- `(2026-12-21, moved to X<n>)`: still open, in group X.

Commit once per group, subject `17_dataset_preprocessing-<group>: <summary>`; Claude presents the
message and the developer commits. Each group ends with its "Done when" checks.

Ground rules for every group:
- **No W&B anywhere in `dataset_preprocessing/`.** Reports hold sample rows, so they are written only
  inside the work folder, never uploaded, never committed (§10).
- **Tests and quick checks use made-up sentences**, never dataset content. Logs print no rows.
- **Nothing under `egs/`, `hfmt/` or `conf/` changes**, and `egs/launch.sh` is not touched.
- **Stage files by name.** Never `git add -A`: `data/` holds the raw data. Claude never commits or
  pushes.
- **Every run on the data is on the cluster and is the developer's**: one step at a time, by name.
  After each step the developer reads the report and decides what runs next and on which rows.
  Items marked **(cluster)** are those runs; Claude supplies the commands.
- **Code is written and tested in the sandbox** (no GPU): the tests and the `fake_score` step.
  Nothing produced there is a result.
- **Suspected until shown** (CLAUDE.md): what the plan read from code or metadata without running it
  is confirmed by a run in its group (LASER's Python limit, how COMET cuts long input, half
  precision, quality scores on untranslated copies).
- **Tests** are standalone scripts that also run under pytest, run inside the CPU environment:
  `python dataset_preprocessing/core/test_<name>.py` and
  `python dataset_preprocessing/steps/<step>/test_step.py`.

## A. Scaffold and the CPU environment (§1, §6, R16)

- [x] `.gitignore`: add `data/` and the `env/` folders under `dataset_preprocessing/`. Check with
      `git status --short` that neither shows up any more.
- [x] Create `dataset_preprocessing/` with `core/`, `steps/`, `tools/`, `conf/`, `conf/subsets/`.
- [x] `local_setting.sh.example`: `HFMT_PREPROCESS_RAW_DIR`, `HFMT_PREPROCESS_WORK_DIR`,
      `HFMT_PREPROCESS_HELDOUT_DIR`. (Two more settings were removed on 2026-12-10 to keep the
      cluster setup simple: a conda location, since `install.sh` assumes `conda` is available, and
      an environment root, since environments always sit in `env/` next to their definition.)
      `local_setting.sh` itself is untracked (add it to `.gitignore`).
- [x] `core/requirements.txt`: PyYAML, numpy, pyarrow, matplotlib, with versions.
- [x] `core/environment.yaml`: the shared CPU environment (Python version, `core/requirements.txt`,
      `fasttext-turbo`).
- [x] `install.sh <cpu|comet_quality|laser_similarity|labse_similarity>`:
  - creates the environment from its `environment.yaml` in the `env/` folder next to it;
  - refuses an unknown name and an environment that already exists; prints the path it used.
- [x] Sandbox: `install.sh cpu` (first outside the repo folder; since 2026-12-10 in `core/env/`).

### Done when
Result (2026-12-09, sandbox, linux-aarch64, conda 26.7.2):
- `install.sh cpu` took about 9 seconds and gave Python 3.12.16, PyYAML 6.0.4, numpy 2.5.5, pyarrow
  26.0.1, matplotlib 3.11.2 and fasttext-turbo 0.1.1; these are now exact pins in
  `core/environment.yaml`, and the install was repeated with the pins.
- Also run: no argument (exit 2), a step whose `environment.yaml` does not exist yet (exit 1), the
  default location (refuses an existing `core/env/`), conda not
  on PATH (exit 1 with a message; rerun on 2026-12-10 after the conda location variable was removed).
- Not yet shown: the same install on the cluster (x86_64, its own conda and glibc). Group J.
- `steps/`, `tools/` and `conf/subsets/` hold a `.gitkeep` until their first file arrives.
- [x] `git status --short` shows no `data/` and no environment folder.
- [x] In the CPU environment, `python -c "import yaml, numpy, pyarrow, matplotlib, fasttext"` works.
- [x] `install.sh` refuses an unknown name and a second install of the same environment.

## B. Core: config, row ids, store (§1, §2, "Terms", "Pass 1 results are computed once")

### B1. Config (`core/config.py`)
- [x] Dataclass schema for the pipeline yaml: name, raw folder, the corpus file list (`file_id`,
      corpus name, source file, target file), `ignore:`, `shard_size`, the `sample:` block, report
      settings (number of sample rows, `length_bands`), and the steps.
- [x] Per step: `name`, `type`, `input`, `slurm` (`partition`, `gres`, `time`, `mem_gb`, `cpus`),
      `array_tasks`, step-specific keys (`model`, `batch_size`, …) and `filters`.
- [x] Per filter: `input`, `keep` conditions, `missing`, step-specific settings
      (`include_traditional`, the `deduplicate` parameters).
- [x] Plain YAML read into the dataclasses, no Hydra or OmegaConf. `${env:NAME}` is expanded by a
      small function.
- [x] Fails before anything is submitted on: an unknown key, a missing environment variable, a
      duplicate step name or `file_id`, a `type` with no `steps/<type>/step.py`, an input that names
      no existing step, filter or subset.
- [x] `SAMPLE=1`: the pipeline name gets `_sample` and the `sample:` block applies.
- [x] Fingerprint of a step: a hash of the step type, the checkpoint and the numeric precision. Not
      batch size, input or Slurm settings.
- [x] The resolved config is saved as `<work folder>/pipeline.yaml` with `git_rev` at each launch.

### B2. Row ids and row lists (`core/rows.py`)
- [x] Row id `(file_id, line)`, lines counted from 1.
- [x] Row list: a Parquet file of row ids. Read, write, and the intersection of several.
- [x] Resolve a name to a row list: `all`, `<step>/<filter name>`, `subsets/<name>`, or a list of
      these (rows in every one).

### B3. Store (`core/store.py`)
- [x] The work-folder layout of §2, under `$HFMT_PREPROCESS_WORK_DIR/<pipeline name>/`.
- [x] Columns: one Parquet file per (step, shard), carrying `file_id` and `line`. A file whose row
      ids do not match the shard's is refused on read.
- [x] Atomic writes: temporary name, rename, then the `.done.json` marker (rows with a value,
      seconds, host, job id, fingerprint).
- [x] Partial shards: a shard file may hold values for only some rows. Writing merges new rows into
      the existing file. Which rows have a value is read from the file, not from the marker.
- [x] Stale detection: a marker whose fingerprint differs from the current config.
- [x] `load_table(pipeline, columns=[...], rows=...)`: one table with the named columns from any
      steps (`<step>.<column>`), plus `file_id`, `line` and the corpus name.

### Done when
Result (2026-12-09, sandbox, CPU environment): 24 tests pass (`test_config.py` 9, `test_rows.py` 4,
`test_store.py` 11), as standalone scripts and under pytest.
- The tests catch breakage: 10 of 10 deliberate faults put into a copy of the code made a test fail
  (merge dropping earlier rows, values out of shard order, a stale shard merged into, a marker
  trusted with another fingerprint, every setting entering the fingerprint, the checkpoint leaving
  it, unknown keys accepted, a missing variable expanding to nothing, intersection as union, a file
  written in place instead of renamed).
- Found while testing: line numbers above 2^31 - 1 would have wrapped in the Parquet files; row ids
  now refuse them.
- Decided while building, and written back into the plan:
  - a step declares its own yaml keys in `step.py` (`STEP_SETTINGS`, `FILTER_SETTINGS`,
    `FINGERPRINT_SETTINGS`), read without importing the step;
  - `keep` in a filter is always the list of conditions, so the de-duplication count is
    `keep_per_group`;
  - step and filter names cannot contain a dot;
  - a shard file holds only the rows that have a value, and a file without a marker holds nothing;
  - new top-level keys: `source_language`, `target_language`, `single_job_slurm`, `heldout_dir`,
    `report`.
- Also added: `core/atomic.py` (atomic writes), `core/testing_support.py` (made-up pipeline and
  step types for the tests), `dataset_preprocessing/__init__.py`.
- [x] `test_config.py`: unknown key, missing variable, `SAMPLE=1` naming, the fingerprint changes
      when and only when the step type, checkpoint or precision changes.
- [x] `test_rows.py`: round trip, intersection, name resolution.
- [x] `test_store.py`: atomic write (a write killed before the rename leaves the old file), markers,
      merge of partial shards, stale detection, a misaligned file is refused, `load_table` across
      two steps.

## C. Ingest and sampling (§3, R9, R12)

- [x] `core/ingest.py`, called by `launch.sh ingest <pipeline yaml>` (one CPU job):
  - reads each listed file pair with `newline="\n"` and copies the text unchanged into shards of
    `shard_size` rows (`shard-00000.jpn`, `.zho`, and `.parquet` with `file_id`, `line`);
  - writes `shards/files.tsv` and `shards/manifest.json` (per file: size, mtime, line count; the
    shard layout);
  - stops on: a file pair in the raw folder that is neither listed nor under `ignore:`, unequal
    line counts, an existing manifest;
  - skips and reports a zero-line file; warns above 2,000 shards.
- [x] Sampling with `SAMPLE=1`: per file a random set of line numbers (`fraction`,
      `minimum_rows_per_corpus`, `seed`), the same on both sides, in file order, with the sample's
      own `shard_size`. A sampled row keeps its real `(file_id, line)`.
- [x] `conf/wmt25_jpn-zho.yaml`: the 21 corpora with fixed `file_id`s in the confirmed order
      (news_commentary, ted2020, qed, paracrawl-2wmt24, paracrawl-2, wikimatrix, ccmatrix,
      multiccaligned, opensubtitles, then the rest); the `-jpn-zho`, `-jpn-zho_CN` and `-zho-jpn`
      names and the `.zho` / `.zho_CN` extensions; the tedtalks `.meta.jsonl.gz` under `ignore:`;
      `shard_size: 250000`; `sample: {fraction: 0.001, minimum_rows_per_corpus: 200, seed: 1,
      shard_size: 5000}`.

### Done when
Result (2026-12-10, sandbox, CPU environment): `test_ingest.py` 13 tests pass, and all 37 core tests
pass as standalone scripts and under pytest. 12 of 12 deliberate faults put into a copy of the code
made a test fail (lines counted from 0, a row key off by one, the sample taking the first lines,
the target side taking other lines, the seed ignored, unlisted files accepted, unequal line counts
accepted, an existing ingest written over, invalid UTF-8 accepted, a carriage return ending a line,
an empty corpus not reported, a last line without a line feed not counted).

Sample ingest of `data/train-parts` (`SAMPLE=1 python -m dataset_preprocessing.core.ingest
dataset_preprocessing/conf/wmt25_jpn-zho.yaml`, 10 seconds):
- 29,225 rows in 6 shards; all 20 non-empty corpora present; tedtalks (no lines) skipped and
  reported.
- Every corpus has at least 200 rows except the two that are smaller than that in full: gnome (50
  lines) and ubuntu `zho` (34 lines), which are taken whole.
- All 58,450 sampled sides equal the raw line their row id names (compared in memory, nothing
  printed).
- The raw line counts recorded at ingest total 27,415,580 and match the plan's table per corpus.
- All 42 raw files are valid UTF-8, so the full ingest will not stop on that.

Decided while building, and written back into the plan:
- `ignore:` takes patterns; the raw folder holds 20 `.valid.*` markers besides the one
  `.meta.jsonl.gz`.
- tedtalks is listed as a pair like the others (file id 21); its two files are empty.
- A line that is not valid UTF-8 stops the ingest, and shards left by an unfinished ingest are not
  written over.
- The order of "the rest" (file ids 10 to 21) puts the two title corpora last.
- `steps:` is empty in `conf/wmt25_jpn-zho.yaml` until groups F to O add them; `heldout_dir` is
  added with `deduplicate` (G), since the sandbox has no held-out files.
- `single_job_slurm` (4 hours, 32 GB, 4 CPUs on `cpu`) is a first guess, to be set in group J.
- [x] `test_ingest.py` on made-up files: `zho_CN` and `zho-jpn` names, an unlisted file refused,
      unequal line counts refused, an existing manifest refused, an empty file skipped, a carriage
      return inside a line keeps the alignment, sampling picks the same lines on both sides and the
      same lines for the same seed, the same row ids in a sample and in a full ingest, and every
      shard line equals the raw line its row id names.
- [x] Sandbox: the sample ingest of `data/train-parts`, run through the ingest module directly
      (`launch.sh` comes in E), gives about 30,000 rows with every non-empty corpus present and at
      least 200 rows per corpus. Counts only are looked at.

## D. The step interface, default filter, default report (§"The step interface", §7, R10, R14, R15)

Note (2026-12-15): the static per-step report built in this group was replaced by the one report
page of group S. The statistics, the chart pictures and `report_sections` remain; the checks below
describe what was built at the time.

### D1. Step interface (`core/step.py`)
- [x] Base class with `compute(rows)`, `filter(table, parameters)`, `report(table, kept,
      parameters)`; `type: <name>` loads `steps/<name>/step.py`.
- [x] A step declares its columns and their types, and whether its directory has its own
      environment.
- [x] `steps/fake_score/`: a test step that scores made-up rows deterministically and counts its
      `compute` calls.

### D2. Default filter
- [x] Conditions on columns, all of which must hold: `equals`, `in`, `at_least`, `at_most`;
      relative to the input row list: `drop_top_fraction`, `drop_bottom_fraction`, `keep_top_rows`,
      `keep_bottom_rows`.
- [x] A condition may name another step's column as `<step>.<column>`.
- [x] A row without a value in a column a condition uses stops the filter, unless `missing: drop`.
- [x] Output in `steps/<step>/filters/<filter name>/`: `kept.parquet`, and `filter.yaml` with the
      input row lists, the parameters, the value each relative condition resolved to, and the counts.

### D3. Default report
- [x] `report.html` with the charts embedded, plus `statistics.json`, `figures/*.png` and
      `samples.tsv`, in the step's `report/` folder (no filter) or the filter's.
- [x] Statistics: rows in, rows with a value, rows kept and dropped, in total and per corpus;
      quantiles of each numeric column; label counts.
- [x] Charts: a histogram per numeric column and a bar chart per label column, with the filter's
      thresholds marked; rows kept per corpus.
- [x] Sample rows (source, target, row id, the step's values): random kept, random dropped, and the
      rows nearest each threshold on both sides. The number is a setting; 0 turns them off.
- [x] Threshold table per numeric column: for a range of thresholds and fractions, the rows each
      keeps, in total and per corpus.
- [x] A hook for step-specific additions (used by G, H and K).

### Done when
Result (2026-12-10, sandbox, CPU environment): `test_filter.py` 10 tests and `test_report.py` 8 tests
pass; all 55 core tests pass as standalone scripts and under pytest.
- The filter and report numbers are checked against values worked out by hand on ten made-up rows
  (scores 1 to 10 in two corpora): thresholds, ties, quantiles, per-corpus counts, the threshold
  table, the rows nearest a threshold.
- 20 of 21 deliberate faults put into a copy of the code made a test fail. Two were not caught at
  first and each got a new assertion (a relative threshold ranking rows that have no value, for a
  whole-number column; a NaN entering the ranking). The one left is not a fault: removing an early
  return that the code after it makes redundant.
- Decided while building, and written back into the plan:
  - the code is three modules: `core/step.py` (interface), `core/filtering.py`, `core/report.py`;
  - a step adds to the default report through `report_sections(context)`, not by replacing it;
  - relative conditions are each resolved on the input rows; ties at a threshold are kept; a
    fraction of the rows is rounded down; NaN fails numeric conditions;
  - a `<step>.<column>` in a condition must name a step of the pipeline (checked when the yaml is
    read);
  - `filter.yaml` records a digest of each input row list (for `status` in group E);
  - the threshold table lists fixed fractions and uses the filter's own rule.
- `steps/fake_score/` scores by a hash of the text and records every `compute` call in
  `compute_calls.tsv` in the work folder.
- [x] `test_filter.py`: each condition; the relative ones against a hand-computed quantile; a
      cross-step column; a missing value stops the filter and `missing: drop` drops the row; the
      resolved values are in `filter.yaml`; rerunning a filter gives the same row list.
- [x] `test_report.py` on a small made-up table: the statistics and the threshold table against
      hand-computed numbers; the near-threshold samples are the rows nearest the threshold; every
      chart file exists and is embedded in `report.html`; sample rows off at 0 leaves no text in
      any output file.
- [x] The developer opens the `fake_score` report once and confirms it is readable:
      `data/preprocess_work/made_up_report_demo/steps/fake_score/filters/upper_70_percent/report/report.html`
      (1,700 made-up rows in three made-up corpora; Claude checked its numbers and looked at two of
      its charts).

## E. Runner, worker, launch scripts, status (§5, §6, R11)

- [x] `core/runner.py`: for a step and an input row list, the pending work units (shards with an
      input row that has no value), split over `array_tasks`.
- [x] `core/worker.py`: runs the work units of one task: reads the shard text for the rows without a
      value, calls `compute`, merges and writes the columns, then the marker.
- [x] `launch.sh <ingest|compute|filter|report|subset|status> <pipeline yaml> [...]`:
  - sources `local_setting.sh`; derives `HFMT_ROOT` itself;
  - `compute <yaml> <step> [--rows <row list>] [--gres <type>] [--rerun-stale]`: one sbatch array
    per launch, `--requeue --open-mode=append`, logs in `steps/<step>/logs/`; submits and returns;
  - `filter <yaml> <step> <filter name>` (writes the row list and, automatically, its report),
    `report <yaml> <step> [--rows <row list>]`, `subset`, `ingest`: single jobs on the `cpu`
    partition;
  - a step is always named; there is no way to launch a group of steps;
  - `compute` refuses a step with stale markers unless `--rerun-stale`.
  - `subset` refuses with "not built yet" until group I adds it.
- [x] `job.sh`: uses the step's environment by path (its own, or the shared CPU one) and runs the
      worker. The wait for a usable GPU (as in `egs/job.sh`) is in the worker, for a launch whose
      `slurm.gres` asked for one; `job.sh` takes only the environment folder and the module.
- [x] Environment flags: `SAMPLE=1`, `DRYRUN=1` (prints the sbatch command), `LIMIT_SHARDS=<n>` (the
      first n pending shards), `LOCAL=1` with `LOCAL_WORKERS=<n>` (no Slurm).
- [x] `--gres gpu:<type>:1` replaces the step's `slurm.gres` for one launch.
- [x] Slurm defaults in the yaml: `partition: cpu` for the CPU steps and single jobs, `partition:
      gpu` for the model steps, `array_tasks` at most 4 on GPU steps (the per-user limit). The yaml
      has no steps yet, so these are written above `steps:` as the starting values; F to O use them.
- [x] `status <yaml>`: per step the shards done, stale, failed and pending, rows computed against
      rows asked for, rows per second and projected hours left; per filter the rows kept and whether
      it is up to date with its inputs; a raw file whose size or mtime changed since ingest.

Result (2026-12-10, sandbox, made-up data only):
- 81 tests pass standalone and under pytest: `test_runner.py` 17, `test_end_to_end.py` 7, the six
  earlier files 57 (two new in `test_rows.py`).
- Mutation checks: 74 deliberate faults, one at a time, in a scratch copy (the planner, the split,
  the sbatch options, the worker and its GPU wait, `status`, `launch.sh`, `job.sh`, row-list
  membership); 73 make a test fail. Six were not caught at first; five got a new test (a failed task's exit code and the
  plan's sample flag were hidden by the `HFMT_ROOT` problem below; a shard turning stale after the
  launch; `job.sh` given a missing environment; `job.sh` running another checkout's code) and one
  was redundant code, now removed. The one left is not a fault: another correct way to write the
  binary search.
- **Found while building, and fixed:**
  - `job.sh` took the repo folder from `HFMT_ROOT` in its environment. The sandbox's shell setup
    exports `HFMT_ROOT` in every new shell, so jobs of a scratch copy ran the real repo's code.
    `job.sh` now runs in the folder it is started in, and `launch.sh` starts it in the repo folder
    (`sbatch --chdir`); it does not read `HFMT_ROOT`. A test launches from a second checkout with
    `HFMT_ROOT` naming the first and checks that the second checkout's worker ran.
  - Row-list membership used numpy's `isin`, which sorts both arrays together: 12 s for one
    250,000-row shard against a list of 24 million made-up keys (22 minutes over 110 shards), in
    the planner and in `load_table` (group B). It is now a binary search in the sorted list: 10 ms.
    Lists that are already sorted are no longer sorted again; `status` on 2 million made-up rows
    with two steps went from 1.5 s to 0.2 s.
- Timed on 2 million made-up rows in eight 250,000-row shards, `LOCAL=1`: ingest 1.6 s, planning a
  compute under 1 s, report 6 s, filter with its report 7 s, status 0.2 s.
- Decided while building, and written back into the plan (§5):
  - each launch writes a plan file, `steps/<step>/logs/compute-<launch>.json`; a task works out
    again at run time which rows have no value, and refuses a yaml whose checkpoint changed since;
  - the split: largest shard first, to the task with the fewest rows so far;
  - a failed shard gets a `.failed.json` marker and does not stop its task;
  - any stale shard refuses the whole step; `--rerun-stale` replaces the stale shards that hold
    input rows;
  - `job.sh` puts the environment's `bin/` first on `PATH`; there is no `conda activate`;
  - whether a job uses a GPU is said once, by the step's `slurm.gres` in the yaml: the worker
    reads it from the plan file and waits for the GPU; `job.sh` is not told. The wait's logic is
    tested with a made-up probe; the real probe (a tensor on `cuda`) can only be tried on the
    cluster (group K);
  - `DRYRUN=1` writes nothing; `LOCAL=1` runs single jobs in the foreground;
  - `filter.yaml` also records the fingerprints of the steps whose columns it read, so `status`
    marks a filter out of date after `--rerun-stale` with another checkpoint;
  - `--rows a,b` for several row lists; `LIMIT_SHARDS=<n>` for the first n pending shards.

### Done when
- [x] `test_runner.py`: pending units, the split over array tasks, the `DRYRUN=1` sbatch command
      (partition, gres, array range, `--requeue --open-mode=append`), `--gres` replacing the GPU
      type, `LIMIT_SHARDS=1`.
- [x] `test_end_to_end.py` with `LOCAL=1` and `fake_score` on made-up files, through `launch.sh`:
      ingest, compute, filter, report; `pipeline.yaml` and `git_rev` are saved; a run killed after
      some shards and rerun computes only the missing shards. Every stored value is compared with
      the value worked out from the row id alone (23 rows, 5 shards), also for the sample.
- [x] Computed once: a second run with a larger input computes only the rows without a value (the
      fake step counts its calls: 12 rows, then 11); a changed checkpoint is reported as stale and
      refused without `--rerun-stale`.
- [x] `status` on that run: the done, stale and pending counts match what the test set up; a filter
      is marked out of date after its input row list changes; a raw file touched after ingest is
      reported.
- [x] `DRYRUN=1 launch.sh ingest` on the real pipeline yaml prints the sbatch command for the full
      ingest and writes nothing; `SAMPLE=1 launch.sh status` on the real sample prints its counts
      (29,225 rows, 6 shards).
- [x] Not verifiable in the sandbox, checked in J1: the sbatch array itself and the use of the
      environment in `job.sh` on the cluster. Shown 2026-12-10: the 8-task array on the `cpu`
      partition gave every one of the 110 shards a value (J1.9). Still to confirm with the
      developer: that no `module load` line had to be added to `local_setting.sh`.
- [x] (2026-12-21, dropped) Not verifiable in the sandbox, checked in J1.10 (optional): requeue.
- [x] (2026-12-21) Not verifiable in the sandbox, checked in K: the wait for a usable GPU.

## F. `length_statistics` (§4, evidence 3.1)

- [x] `steps/length_statistics/step.py`, columns:
  - `source_characters`, `target_characters` (on the text as it is), `length_ratio` (source ÷
    target; empty when a side is empty), `source_equals_target`, `has_empty_side`;
  - junk-rule columns on a Unicode NFKC copy of each side: `source_non_letter_share`,
    `target_non_letter_share` (whitespace aside; kana and Han are letters), `numbers_match` (digit
    sequences equal in any order, separators inside a number removed), `brackets_match`
    (`()[]{}【】〔〕`; corner brackets not counted), `source_longest_repeated_run`,
    `target_longest_repeated_run`.
- [x] Pipeline yaml entry with the `basic` filter: `has_empty_side` false, `source_equals_target`
      false. No default filter on the junk-rule columns or on length.
- [x] `README.md`: the columns, an example of a relative rule for outliers
      (`drop_top_fraction`), the limits (numbers in kanji are not parsed; thresholds from
      Latin-script papers do not transfer).

Result (2026-12-10, sandbox):
- `test_step.py`: 4 tests on 18 made-up pairs, every column of every pair against a value worked
  out by hand in the test's comments. Two of my hand counts were wrong and were corrected (a
  13-character line counted as 14; NFKC turns an ideographic space into an ordinary one, which
  makes a run of 2); the code was right both times. All 85 tests of the pipeline pass, standalone
  and under pytest.
- Mutation checks: 31 deliberate faults in a scratch copy of the step and of its yaml entry; all
  31 make a test fail. Three were not caught at first and got a made-up pair each (full-width
  letters against ordinary ones; a combining mark that NFKC cannot merge; `㈱`, which NFKC expands
  to `(株)`).
- On the real sample (29,225 rows, counts only): the step's counts equal an independent pass over
  the shard text: 335 identical pairs, 0 empty sides, 1,117,324 source and 882,068 target
  characters. `basic` keeps 28,890 rows. About 70,000 rows per second per task.
- Decided while building, and written into the plan (§4) and the step's README: whitespace-only is
  an empty side; a combining mark counts with its letter; a decimal point is a separator inside a
  number; brackets are compared by their total number; the yaml gives the step 8 tasks of one CPU.

### Done when
- [x] `test_step.py` on made-up lines: every column; full-width digits; a number in kanji on one
      side gives `numbers_match` false; corner brackets ignored; a repeated character; an empty side.
- [x] Sandbox: `LOCAL=1 SAMPLE=1` compute, report and `basic` filter run; the report opens. Both
      reports hold all 11 columns and 12 charts each; Claude read their structure and aggregate
      numbers, not the sample rows.
- [x] Not verifiable in the sandbox, checked in J1 (J1.11): the step on all 27.4M rows on the
      cluster, where the identical pairs must come to 254,527 (measured ahead on the raw files).
      Shown 2026-12-14 from the pulled output: exactly 254,527.

## G. `deduplicate` (§4, R5, evidence 3.2 and A5)

Rebuilt on 2026-12-15 (the first version, commit `ca3b5c1`, had its own grouping filter and report
tables): every comparison is a column, so the report page has a control for it.

- [x] Nine 64-bit hashes per row (pair, source, target × `exact`, `normalised`, `loose`), with a
      hash that is the same on every machine (`hashlib.blake2b`, 8 bytes; not Python's `hash`).
      The pair is the source, a line break, the target. Stored, kept out of the report.
  - `normalised`: NFKC, whitespace collapsed, case folded.
  - `loose`: normalised, then every digit replaced by 0 and punctuation, symbols, control
    characters and whitespace removed.
- [x] Nine columns `<match>_<text>_earlier_copies`: the rows before a row with the same text, in
      the order of the data, counted among all ingested rows. Pass 1 is one task that reads every
      shard.
- [x] Three flags `equals_heldout_<text>`, from the step's `heldout_files` (file pairs under
      `heldout_dir`); the files are checked before the compute is submitted (`Step.check_compute`).
- [x] Pipeline yaml entry: `heldout_files` listing WMT24++ and the WMT24 test set, and the filter
      `exact_pair` as conditions (`pair_exact_earlier_copies` at most 0, `equals_heldout_exact` false).
- [x] Report addition: the exact pairs that datasets share.
- [x] `README.md`: the columns, the filter, the limits (counts are among all rows; no choice by score).
- [x] Removed with the first version: the own filter and its settings, `FilterOutcome.details`,
      `Step.check_filter`, and the page for a step without a column to chart.

Result (2026-12-16, sandbox, written with groups H to O):
- `steps/deduplicate/test_step.py`: 9 tests on 8 made-up pairs in three shards; all pass. 11
  deliberate faults in a scratch copy of the step each make a test fail.
- Two tests had gone stale when `length_statistics/basic` got `deduplicate/exact_pair` as its
  input (commit `2d8610b`): `steps/length_statistics/test_step.py` and one test of
  `core/test_report_server.py` read the step's entry from the real yaml, whose filter input no
  longer exists in a one-step test pipeline. Both now use `testing_support.real_step_entry`, which
  sets the inputs to `all`.

### Done when
- [x] `test_step.py`: the three text levels on made-up lines; the hashes of fixed made-up lines
      equal values written in the test (so they are the same on every machine); the counts of
      made-up rows spread over several shards, for every comparison, against values worked out by
      hand; held-out matches on either side and at each level; a missing held-out file stops the
      launch; `exact_pair` keeps the hand-picked rows.
- [x] The existing tests still pass (`core/test_*.py`): all 19 test files, 2026-12-16.
- [x] (2026-12-21, outdated) Not verifiable in the sandbox, checked in J2: on all rows `pair_exact_earlier_copies` is above
      0 for 687,539 rows (the first version's filter, sandbox, 2026-12-15; the plan's earlier
      687,540 is one more, unexplained), and the held-out flags against the real files.

## H. `language_id` (§4, R4, R17, evidence 3.3 and A2 to A4)

- [x] GlotLID v4 from `cis-lmu/glotlid`, loaded with `fasttext-turbo`, full label set. The file is
      `model_v4.bin` at a fixed revision (the same bytes as `model.bin` on 2026-12-15, under a name
      that stays). It is downloaded once into `<work_dir>/models/` by the first task that needs
      it; tasks that start together wait for that one. No new setting: the place follows from
      `work_dir` (decided while building, see "Decided while building" below).
- [x] Copy OpenCC's `TSCharacters.txt` and `STCharacters.txt` into the step directory with the
      Apache 2.0 notice (`steps/language_id/opencc/`), and build from them the two sets: 3,197
      characters that are only Traditional and 3,804 that are only Simplified.
- [x] Columns per side (`source_`, `target_`): `label`, `label_probability`, `kana_characters`,
      `han_characters`.
- [x] Target script columns: `target_traditional_only_characters`,
      `target_simplified_only_characters`, `target_script` (`traditional` when the first count is
      larger, `simplified` when the second is, `undetermined` when equal).
- [x] The `include_traditional` filter setting: `false` drops rows whose `target_script` is
      `traditional`; undetermined rows are kept either way. It is applied as a condition
      (`Step.filter_conditions`, new in the core), so the page shows it as ticked boxes.
- [x] Pipeline yaml entry with the filter `jpn_cmn`: `source_label` equals `jpn_Jpan`,
      `target_label` equals `cmn_Hani`, `target_kana_characters` at most 0, `include_traditional:
      false`; its input is `length_statistics/basic`.
- [x] Report additions: the three most frequent labels per dataset for each side; per dataset
      the rows where the label and the character counts disagree; per length band the lines with
      the expected label and the probability;
      per dataset the rows with a Traditional target (what `include_traditional: false` removes),
      the sources without kana and the targets with kana. What the filter removes per dataset is
      on the page itself.
- [x] `README.md`: the columns, the filter, the stricter conditions that need no code (kana
      required in the source, a probability threshold).

Result (2026-12-16, sandbox):
- `test_step.py`: 14 tests on 18 made-up pairs with a made-up model in GlotLID's place; every
  column of every pair against a value worked out by hand. All pass. 30 deliberate faults in a
  scratch copy of the step, the filter and the report engine each make a test fail.
- The control with the real model (`model_v4.bin`, 781 MB, downloaded into the sandbox's scratch
  folder): three made-up Japanese lines get `jpn_Jpan`, three Simplified Chinese ones `cmn_Hani`.
  Of nine made-up Traditional Mandarin lines, eight get `cmn_Hani` and one `yue_Hani` (0.91). So
  with `include_traditional: true` the condition on `cmn_Hani` still drops some Traditional rows;
  the step's README says how to keep them. About 28,000 lines per second on one thread.
- **Short Chinese lines often get another label** (real model, made-up words): of 20 Simplified
  Chinese words of two to four characters, 7 got `cmn_Hani`, 5 `wuu_Hani`, 2 `yue_Hani`, 1
  `hak_Hani` and 5 `jpn_Jpan`. Twenty words show the effect, not its size; 11 % of the rows are
  titles. The report's last section therefore also gives, per length band, how many lines get the
  expected label. To read before `jpn_cmn` is run on everything (J2).
- The file has 2,580 labels, not the 2,060 the plan took from the model card.
- The page of the step, run with the page's script under node on the made-up pipeline: it opens
  with `jpn_cmn` set (four conditions, the setting among them), and shows the four sections.
- Not run: the step on the sample or on the data (J2).

Decided while building (written into the plan, §4, and the step's README):
- The model file's place is `<work_dir>/models/<repository>/<revision>/<file>`, shared by the
  sample and the full pipeline. The todo asked for a setting; a place that follows from `work_dir`
  needs none.
- `target_kana_characters` is `at_most: 0`, not `equals: 0`: the same rows, and the page has a
  control for it (a number's controls are at least and at most).
- `jpn_cmn` reads `length_statistics/basic`, as `basic` reads `deduplicate/exact_pair`, so its page
  opens on the rows the earlier filters keep. The plan's `input: all` is one word away.
- A side without text gets the label `no_label` and no probability: fastText gives an empty line a
  label of its own (`eng_Brai` with 0.18).
- Kana letters only: the middle dot and the long-vowel mark do not count, since both occur in
  Chinese text. A character that both OpenCC tables convert counts for neither script (5).

### Done when
- [x] `test_step.py`: character counts; `target_script` on made-up Simplified, Traditional, mixed
      and shared-character lines; `include_traditional` on and off.
- [x] Control with the model: made-up Japanese and Simplified Chinese lines get `jpn_Jpan` and
      `cmn_Hani`; Traditional ones the label of a Chinese variety (one of nine got `yue_Hani`).

## I. Subsets (§8, R8, R10, R18)

- [x] (2026-12-21, moved to X1) `core/subset.py`, called by `launch.sh subset <pipeline yaml> <subset yaml>`:
  - recipe: `name`, `rows` (intersection of row lists), `sort_by` (one column, optional), `pool`,
    `take`, `method` (`top` | `random`), `seed`;
  - a row without a value in `sort_by` stops it, unless told to drop;
  - writes `subsets/<name>/<name>.jpn` and `.zho` (text unchanged, in row order), `kept.parquet`,
    a copy of the recipe, and a report.
- [x] (2026-12-21, moved to X1) Subset report: the default report on the kept rows, composition per corpus against the input,
      and the source and target lengths against the WMT25 test paragraphs (median 37 characters,
      90th percentile 223).
- [x] (2026-12-21, moved to X1) `conf/subsets/`: example recipes at 10k, 100k and 1M from one pool.
- [x] (2026-12-21, moved to X1) A subset is usable as input: `compute <yaml> <step> --rows subsets/<name>`.

### Done when
- [x] (2026-12-21, moved to X1) `test_subset.py`: intersection of row lists, sort, pool, `top` and `random`, the same seed
      gives the same rows, the output files are line-aligned.

## J. The CPU steps on the cluster (build item 6)

One step at a time; the developer reads each report before the next step. J1 can run now (A to F
are built); J2 waits for G, H and I. Report results by item number; Claude ticks them.

Every command is run from the repo folder on a login node. Set these once per shell:

```bash
pipeline=dataset_preprocessing/conf/wmt25_jpn-zho.yaml
launch="bash dataset_preprocessing/launch.sh"
source dataset_preprocessing/local_setting.sh
work=$HFMT_PREPROCESS_WORK_DIR
python=dataset_preprocessing/core/env/bin/python      # the CPU environment's Python
```

### J1. Ingest and `length_statistics` (can run now)

Setup
- [x] **J1.1 (cluster)** `cp dataset_preprocessing/local_setting.sh.example dataset_preprocessing/local_setting.sh`
      and set `HFMT_PREPROCESS_RAW_DIR` and `HFMT_PREPROCESS_WORK_DIR` (the held-out folder is not
      needed until G). Then `bash dataset_preprocessing/install.sh cpu`, from a shell in which `conda`
      works (`command -v conda` prints something; `source install/path.sh` makes it so). Note
      whether a C++ compiler was needed (fasttext-turbo), and any error.
- [x] (2026-12-21) **J1.2 (cluster)** The tests in that environment, on the login node (seconds; made-up data):
      ```bash
      for test in dataset_preprocessing/core/test_*.py dataset_preprocessing/steps/*/test_step.py \
                  dataset_preprocessing/tools/test_*.py; do $python $test 2>&1 | tail -1; done
      ```
      Expected, in the loop's order: 9, 7, 10, 13, 8, 20, 11, 6, 18, 11 passed for the ten core files,
      then 4 and 4: 121 in all. `test_report_server.py` needs fastapi and uvicorn, which an
      environment installed before 2026-12-15 does not have: it then prints "skipped" (110 in
      all). The server is only needed where reports are looked at; to add the packages anyway:
      `$python -m pip install fastapi==0.115.14 uvicorn==0.34.3`. Its tests that run the page
      need `node`; without it they say they were skipped and still count as passed.

The full data
- [x] **J1.8 (cluster)** `$launch ingest $pipeline`; when it has ended, `$launch status $pipeline`,
      `cut -f2,5 $work/wmt25_jpn-zho/shards/files.tsv`, `du -sh $work/wmt25_jpn-zho/shards`, and the
      job's `Elapsed` and `MaxRSS` from `sacct`.
- [x] (2026-12-21) **J1.9 (cluster)** `$launch compute $pipeline length_statistics` (8 tasks). While it runs, cancel
      one task: `scancel <job id>_3`. When the others have ended: `$launch status $pipeline`, then the
      same `compute` command again, then status once more.
- [x] (2026-12-21, dropped) **J1.10 (cluster)** Optional, during a compute: `scontrol requeue <job id>_<task>`. The task's log
      then shows a second `job.sh:` line with `restart 1`, and the shards it had done are skipped.
- [x] **J1.11 (cluster)** `$launch report $pipeline` (first run on 2026-12-10 with the per-step
      report of that time: `report $pipeline length_statistics`). The developer reads the report.
      Since 2026-12-15 the job writes `statistics.json` and `sections.json` only, and the pages
      are served where the pulled folder is: `bash dataset_preprocessing/launch.sh serve $pipeline`
      (group U). To be run again on the cluster with the new code.
      The flag counts without opening it:
      ```bash
      $python -c "import json,sys; s=json.load(open(sys.argv[1])); [print(k.split('.')[1], v['counts']) for k,v in s['columns'].items() if v.get('kind')=='flag']" \
          $work/wmt25_jpn-zho/report/statistics.json
      ```
- [x] (2026-12-21, left as it is) **J1.12 (cluster)** The developer decides whether `basic` stays as it is or gets a length, ratio or
      junk rule (README of the step), then `$launch filter $pipeline length_statistics basic` and status.
- [x] (2026-12-21, not recorded) **J1.14 (cluster)** `time $launch status $pipeline` and `time DRYRUN=1 $launch compute $pipeline length_statistics`.

#### Done when (J1)
- [x] (2026-12-21) J1.1: the environment installs; `$python -m pip freeze` shows the five pinned versions (PyYAML
      6.0.4, numpy 2.5.5, pyarrow 26.0.1, matplotlib 3.11.2, fasttext-turbo 0.1.1). Whether
      a compiler was needed is written into the plan.
- [x] (2026-12-21) J1.2: 121 tests pass on the cluster, or 110 with the server's file skipped (x86_64; the sandbox is aarch64).
- [x] J1.8: **27,415,580 rows in 110 shards** (status, 2026-12-10; raw files unchanged since the
      ingest).
- [x] J1.8: `files.tsv` shows these 21 line counts, in this order: 1,625; 15,982; 18,098; 4,602,328;
      83,892; 1,325,674; 12,403,136; 4,280,695; 1,267,153; 23,132; 124,260; 12,472; 118,258; 68,952;
      12,214; 50; 34; 226; 1,661,283; 1,396,116; 0 (pulled output, 2026-12-14). The ingest took
      2 minutes as one job; the shards are 4.4 GB. Its memory was not looked up (`sacct`).
- [x] J1.9: the full compute ended with `110 done, 0 stale, 0 failed, 0 pending` and
      `27,415,580 of 27,415,580 input rows have a value` (status, 2026-12-10). Speed: **25,477 rows
      per second per task** on the cluster (the sandbox gave about 70,000 on the sample), so about
      18 minutes of task time for all rows, a little over 2 minutes with 8 tasks.
- [x] (2026-12-21) J1.9, resume: after a `scancel` of one task, status shows pending shards and `0 failed`, and
      the second launch lists only those shards in its plan. Not shown yet; it needs a compute that
      is still running, so it can be done on the next step instead (J2).
- [x] J1.11: `source_equals_target` is true for **254,527** rows (measured ahead on the raw files).
      No row has an empty side, so `basic` will keep 27,161,053 rows. Review of the whole output:
      `analysis/2026-12-14_wmt25_jpn-zho_length_statistics/summary.md`.
- [x] (2026-12-21, left as it is) J1.12: `basic` exists on the full data, status shows it up to date, its row count is noted.
- [x] J1.13, row identity: the tool prints `SAME` for all 29,225 sampled rows and 11 columns
      (2026-12-14: the sample computed in the sandbox, aarch64, against the cluster's values, x86_64).
      Also, for all 27,415,580 rows: the raw files here have the sizes the cluster recorded, a local
      ingest gives the same row ids in all 110 shards, and the cluster's stored lengths and
      identical-pair flag equal those of the local text, with no row differing.
- [x] (2026-12-21, not recorded) J1.14: the two times are noted (group E measured seconds on made-up rows only).
- [x] (2026-12-21, requeue dropped) E's array-and-environment item is ticked (2026-12-10); requeue waits for J1.10 and the wait
      for a usable GPU for K.

Found while preparing J1.11 (2026-12-10): the report counted rows per corpus by name about a hundred
times, 8.5 s each on 27.4M rows. It now counts by number (`CorpusIndex` in `core/report.py`). On
27,415,580 made-up rows in the sandbox the report takes 17 s and 3.2 GB (4 million rows: 61 s before,
3 s after, identical statistics). Not yet timed on the cluster.

Report changed after the developer read the first full report (2026-12-14 and 2026-12-15): charts
name both axes and write their numbers out with the number on every bar, quantiles are one table
line with named points, and the sample-row table gives its width to the text. Explanation paragraphs
under every heading were added on the 14th and removed on the 15th at the developer's request: the
page holds no help text. The expectations are in `CLAUDE.md`. Tests: 13 in `test_report.py`. Claude
looked at the charts, but the sandbox has no browser (its download is blocked pending an approval
for storage.googleapis.com), so the page layout has not been seen rendered.

Local preview (2026-12-14, sandbox, `data/preprocess_work/wmt25_jpn-zho/`): a local ingest (36 s) plus
the cluster's `length_statistics` values copied next to it. The report in the new layout took 20 s
end to end and its statistics are identical to the cluster's; `basic` took 21 s and keeps 27,161,053
rows (254,527 dropped). This is a preview for reading: the cluster's own `basic` (J1.12) is still to
be run, since the next steps there take it as input.

Results so far (2026-12-14, from the output pulled with `dataset_preprocessing_output/sync.sh`): the
full ingest (2 minutes), the full `length_statistics` compute (8 tasks, 3 minutes wall-clock, no
failed shard, clean logs) and its report (19.5 minutes, with the code from before the per-corpus
counting fix) have run at commit `04d7249`. Loading all 11 columns of all rows takes 4 s. Still open:
the `basic` filter (J1.12), the cancel-and-relaunch test (J1.9) and the timings of `status` (J1.14).

The sample commands were taken out of this todo on 2026-12-15 at the developer's request: J1.3 to
J1.7 and J1.13 here, the `SAMPLE=1` items of J2, and the sandbox sample runs of F to I. The steps
are run on the full data directly.

### J2. `deduplicate`, `language_id`, subsets (after G, H and I)

- [x] (2026-12-21) **(cluster)** `HFMT_PREPROCESS_HELDOUT_DIR` in `local_setting.sh`.
- [x] (2026-12-21) **(cluster)** `deduplicate`: compute, report. Developer decides `match` and `text` (compare
      with the counts measured ahead in §4) and runs the filter. Note the held-out matches, and the
      filter's time and memory on all rows (estimated, not measured, in the plan).
- [x] (2026-12-21) **(cluster)** `language_id`: compute, report. Developer decides the filter (kana in the
      source, a probability threshold, `include_traditional`) and runs it.
- [x] (2026-12-21) Developer decides from the three reports what happens to the title corpora (wikititles,
      xlent) before GPU time is spent on them.
- [x] (2026-12-21, moved to X5) R17 check, counts only, on an existing run's `test0.pred.trg`: whether today's models already
      write Traditional characters (the two `grep -c` commands in the plan).
- [x] (2026-12-21, optional, not done) Optional practice (evidence N9): read 100 sample rows per corpus from the reports, if a
      reader of the languages is available.

#### Done when (J2)
- [x] (2026-12-21, outdated) The reports' counts against those measured ahead on the raw files (plan §4, evidence A3). A
      difference is explained before going on:
  - repeated exact pairs: 687,540 rows removed (before held-out matches); `normalised` about
    857,211 and `loose` about 2,601,772 (the earlier script's normalisation may differ slightly);
  - target rows with kana: 136,051; source rows without kana: 2,488,211;
  - Traditional targets: at least 1,018,333 rows (the earlier count was a lower bound).
- [x] (2026-12-21) The three filters exist on the full data, `status` shows them up to date with no failed or
      stale shards, and the number of rows in all three is noted.
- [x] (2026-12-21) The row list that the first GPU steps will take as input is fixed in the pipeline yaml.

## K. `comet_quality` (§4, R1, R2, R3, R6, evidence 3.4)

### K1. Length statistics in the quality steps' reports (core, testable without a model)
- [x] One function in the core report code (`core/report_lengths.py`,
      `score_by_length_sections`), used by `comet_quality`, `laser_similarity` and
      `labse_similarity`; it reads the lengths and the ratio from `length_statistics` for the same
      rows and leaves the section out with a note when they are missing. Its sections follow
      `CLAUDE.md` "Dataset preprocessing reports": named axes, numbers written out, no help text.
- [x] Score by length band, by source length and by target length: rows, share of rows, mean,
      median, 10th and 90th percentile; a chart of the median with the 10th to 90th range.
      `length_bands` default edges 10, 20, 40, 80, 160, 320.
- [x] Spearman correlation of the score with source length, target length and the ratio, over all
      rows and per corpus.
- [x] When a filter ran: per band the rows in and the share kept; median and 90th percentile of
      source and target length for the input, kept and dropped rows.
- [x] Threshold table: the median source and target length of the rows each threshold keeps, for
      dropping the lowest and for dropping the highest rows.

Result (2026-12-16, sandbox): `core/test_report_lengths.py`, 11 tests on 12 made-up rows in two
datasets, every number against a value worked out by hand; all pass. 16 deliberate faults: 14 make
a test fail; the other two change nothing that can be seen (a row without a value has the flag
false; a table without lengths is turned away one line later). The two chart pictures were
rendered with made-up numbers and looked at: both axes named, the median written next to each
point, numbers written out (a first version wrote 4.5e+03 and was corrected).

### K2. The step
- [x] `steps/comet_quality/environment.yaml`: `unbabel-comet==2.2.7`, Python 3.11, torch 2.10.0
      (cu128, as the `hfmt` environment) and `transformers<5`; includes `core/requirements.txt`.
      Written from the packages' metadata; not installed anywhere yet (K3).
- [x] `step.py`, parameterised by `model:`; source as `src`, target as `mt`; one `predict` call per
      shard; only the score is kept from xCOMET's output. A pair with an empty side gets no score.
- [x] Half precision by default on GPU; the precision is part of the fingerprint. **`predict()` of
      2.2.7 has no precision option** (read in `comet/models/base.py` at the tag `v2.2.7`), so the
      step calls `model.half()` on the loaded checkpoint when a GPU is there. Suspected to work,
      untested: the control in `test_step.py` compares it with full precision on the cluster.
- [x] `input_tokens` and `input_truncated`: the pair's length in the model's tokens, and whether
      COMET cuts it, with the limit read from the loaded model. Read in 2.2.7 (not run): the order
      is target then source, each side is first cut alone at the limit minus 2, and the joined
      input keeps its first 512 tokens. The flag is true exactly when tokens are lost. COMET's own
      condition is true for one more length (a joined input of exactly 512 tokens), where its cut
      removes nothing, so the step does not copy it.
- [x] Report additions: K1, and the share of truncated rows in total, per corpus and per length
      band.
- [x] Pipeline yaml entries for `cometkiwi22` (`Unbabel/wmt22-cometkiwi-da`), `cometkiwi23_xl`,
      `xcomet_xl`, `xcomet_xxl`, each with its `slurm` block; none runs until launched by name.
      Their input is `language_id/jpn_cmn`; `cometkiwi22` has the plan's example filter `upper_half`.
- [x] `README.md`: the columns, the checkpoints, the gated-model setup, the length statistics, and
      what to check on the cluster.

Result (2026-12-16, sandbox): `test_step.py` has 6 tests that run with a made-up model in COMET's
place (what the model is asked, scores, token counts and the flag against hand-computed values,
half precision only on a GPU, the report sections); all pass, and 10 deliberate faults each make
one fail. Its seventh test is the control with the real model and is skipped in the sandbox.
**Nothing of this step has run with COMET.**

### K3. On the cluster
- [x] (2026-12-21) **(cluster)** The developer accepts the four checkpoints' licences and makes a token available
      to jobs (R3).
- [x] (2026-12-21) **(cluster)** `install.sh comet_quality`.
- [x] (2026-12-21) **(cluster)** `LIMIT_SHARDS=1 compute <yaml> cometkiwi22` (a100 or `--gres gpu:l40s:1`):
  - the model loads; rows per second and GPU memory noted; `status` projects the full run;
  - control: made-up correct pairs score above deliberately mismatched ones;
  - `input_truncated` is true for a made-up pair longer than the input and false for a short one;
  - I9: on rows whose two sides are identical, how the scores compare with the rest (counts and
    quantiles only).

### Done when
- [x] `core/test_report_lengths.py` (its own file, not `test_report.py`): bands, per-band
      statistics and Spearman against hand-computed values on a made-up table (`fake_score`), kept
      share per band, the section left out when the lengths are missing.
- [x] (2026-12-21) On the cluster, `steps/comet_quality/test_step.py` with made-up sentences: correct pairs
      score above mismatched ones; `input_truncated` is true exactly for the pair that COMET's own
      tokenised input shows as cut. Written, not run: it needs the step's environment and a GPU.
- [x] (2026-12-21, moved to X5) Half precision against full precision on a few thousand rows of the pilot shard: the scores
      agree to three significant figures (the plan's claim from [Zouhar24]); the largest difference
      is noted. The control in `test_step.py` does it on 16 made-up pairs first.
- [x] (2026-12-21) The pilot ran on a GPU through `job.sh` (environment used by path; the worker's log shows
      the GPU wait passing, on the first try or after a retry), and
      its report shows the length statistics and the truncation share.
- [x] (2026-12-21, moved to X4) Rows per second and GPU memory are written into the plan's R2.

## L. The check against published human annotations (§9, R6; build item 8)

**Dropped on 2026-12-21, not built.** Every model it was to choose between has run on the data.

- [x] (2026-12-21, dropped) `tools/prepare_wmt24_annotations.py`: reads `mqm_generalMT2024_jazh.tsv` (public, from
      `github.com/google/wmt-mqm-human-evaluation`) and writes a raw folder with one line-aligned
      file pair (source, translation; error-span markers removed) and `human_scores.tsv` (per line:
      system, document, segment, score). Score: minor 1, major 5, minor punctuation 0.1,
      non-translation 25.
- [x] (2026-12-21, dropped) `conf/wmt24_jpn-zho_annotations.yaml`: a second pipeline over that folder with the quality
      steps only, each with `input: all`.
- [x] (2026-12-21, dropped) `tools/quality_model_check.py <that yaml>`: per model, written to `quality_model_check.md`
      and `.json` in that pipeline's work folder:
  - pairwise accuracy over pairs of translations of one source segment whose human scores differ;
  - the same per length band of the source;
  - among translations with no error: mean score per length band and its Spearman correlation
    with length.
- [x] (2026-12-21, dropped) **(cluster)** Prepare, ingest (8,400 rows, one shard), `compute` for `cometkiwi22`,
      `cometkiwi23_xl`, `xcomet_xl`, `xcomet_xxl`, then the check. Note for each larger model
      whether it loads, its GPU memory in half precision and its rows per second (R2).
- [x] (2026-12-21, dropped) Developer reads the table: which larger models order ja→zh better than `cometkiwi22`.

### Done when
- [x] (2026-12-21, dropped) Tests: the prepare script on a made-up annotation file (weights, markers removed, one line per
      translation); pairwise accuracy against a hand-computed value.
- [x] (2026-12-21, dropped) The prepared files against the counts measured ahead (evidence A4): 8,400 lines, 560 source
      segments with 15 translations each, 4,224 translations with a human score of zero.
- [x] (2026-12-21, dropped) Self-checks of `quality_model_check.py` on the real file: the human score used as if it were
      a model gives an accuracy of 1.0, and a column of random numbers gives about 0.5.
- [x] (2026-12-21, dropped) The check's table exists for the four COMET checkpoints, with 8,400 rows scored by each.

## M. `cometkiwi22` on the full data (build item 9)

- [x] (2026-12-21) **(cluster)** `compute <yaml> cometkiwi22` on the rows kept by the CPU steps' filters
      (`array_tasks: 4`). `status` until done; resume with the same command after a time limit.
- [x] (2026-12-21, the filter: moved to X2) **(cluster)** `report <yaml> cometkiwi22`. Developer reads the score distribution per corpus,
      the score by length band and the truncation share, and decides the first filter (a relative
      cut).
- [x] (2026-12-21, optional, not done) One-sided de-duplication by score is now usable: an example filter
      `match: source, keep_per_group: 3, rank_by: cometkiwi22.score` in the yaml, run if the developer wants it.

### Done when
- [x] (2026-12-21) Every input row has a score: `status` shows full coverage and no failed or stale shards.
- [x] (2026-12-21) The pilot shard's rows were skipped, not scored again (its marker's row count and time are
      unchanged apart from the rows added).
- [x] (2026-12-21) Rows per second over the full run are in line with the pilot; the report exists.

## N. `laser_similarity` (§4, R1, R7, evidence 3.5)

An initial pass, not a requirement: if the environment cannot be made to work, the group is closed
as dropped and nothing else changes.

- [x] `steps/laser_similarity/environment.yaml`: `laser_encoders==0.0.2`, `fairseq==0.12.2`,
      Python 3.10, `pip=24.0`, compilers, `numpy==1.23.5`, torch 2.10.0. Every pin is suspected
      from metadata and known reports, not shown; the step's README lists each with its check.
      `core/requirements.txt` now allows numpy from 1.23 (it said 1.26) so that this environment
      can include it.
- [x] `step.py`: LASER2 embeddings of both sides with `laser_encoders`, column `cosine`. The
      library encodes one sentence per batch unless told otherwise (read in its `models.py`); the
      step sets batches of 12,000 tokens, as LASER's own script does. Report additions: K1.
- [x] Pipeline yaml entry in `wmt25_jpn-zho.yaml`. The second pipeline is group L's.

Result (2026-12-16, sandbox): `test_step.py`, 3 tests with a made-up encoder (cosines against
hand-computed values, the batch setting, the report sections); all pass, 4 deliberate faults each
make one fail. The control with the real model is skipped. **Nothing of this step has run with LASER.**
- [x] (2026-12-21) **(cluster)** `install.sh laser_similarity`; the import works on the chosen Python.
- [x] (2026-12-21) **(cluster)** Pilot shard: loads, rows per second, the made-up control.
- [x] (2026-12-21, dropped with L) **(cluster)** Add its scores to the check (L) and rerun `quality_model_check.py`.
- [x] (2026-12-21) **(cluster)** Full run on the same rows as `cometkiwi22`; report; developer reads it.

### Done when
- [x] (2026-12-21) The pilot's control passed: made-up correct pairs score above mismatched ones.
- [x] (2026-12-21, the check's table dropped with L) The step ran on all input rows (`status`: full coverage, no failed shards) and its column is
      in the check's table; or the group is marked dropped with the reason.

## O. `labse_similarity` (§4, R7, evidence 3.5)

- [x] `steps/labse_similarity/environment.yaml`: `sentence-transformers==6.3.0` (needs
      transformers 5), Python 3.12, torch 2.10.0. Not installed anywhere yet.
- [x] `step.py`: `sentence-transformers/LaBSE` embeddings of both sides, columns `cosine` and
      `input_truncated` (either side longer than the model's 256 tokens, the two tokens around
      the text included; the limit is read from the loaded model). Report additions: K1 and the
      truncation share.
- [x] Pipeline yaml entry in `wmt25_jpn-zho.yaml`. No default threshold, so no filter. The second
      pipeline is group L's.

Result (2026-12-16, sandbox): `test_step.py`, 4 tests with a made-up encoder (cosines and the flag
against hand-computed values, the device, the report sections); all pass, 5 deliberate faults each
make one fail. The control with the real model is skipped. **Nothing of this step has run with LaBSE.**
- [x] (2026-12-21) **(cluster)** `install.sh labse_similarity`.
- [x] (2026-12-21) **(cluster)** Pilot shard: loads, rows per second, the made-up control, `input_truncated` on a
      made-up long line.
- [x] (2026-12-21, dropped with L) **(cluster)** Add its scores to the check (L) and rerun `quality_model_check.py`.
- [x] (2026-12-21) **(cluster)** Full run on the same rows as `cometkiwi22`; report; developer reads it against
      the published cut-offs (0.5 to 0.7), keeping in mind that the JParaCrawl Chinese rows were
      already cut at 0.7.

### Done when
- [x] (2026-12-21) The pilot's control passed, and `input_truncated` is true only for the made-up long line.
- [x] (2026-12-21, the check's table dropped with L) The step ran on all input rows (`status`: full coverage, no failed shards) and its column is
      in the check's table.

## P. The larger models and the first subsets (build item 12, R2, R8, R18)

- [x] (2026-12-21, L dropped) Developer decides, from the check (L) and the reports of M to O, which of `cometkiwi23_xl`,
      `xcomet_xl` and `xcomet_xxl` to run, and on which rows.
- [x] (2026-12-21) **(cluster)** For each chosen model: pilot shard, then `compute <yaml> <step> --rows <row
      list>` (`xcomet_xxl` on a100 or l40s); report.
- [x] (2026-12-21, moved to X1) **(cluster)** First subsets from one pool at 10k, 100k and 1M; their reports show the
      composition per corpus and the lengths against the test set.
- [x] (2026-12-21, outdated) Worth comparing in the first subsets (developer's choice): `loose` against `exact`
      de-duplication, and one-sided de-duplication by score.
- [x] (2026-12-21, moved to X1) A dataset yaml example listing a subset's two files as `data.train` (absolute paths), for
      the README. The training comparison itself, including the base model without fine-tuning, is
      outside this feature.

### Done when
- [x] (2026-12-21, moved to X1) At least one subset exists at each of the three sizes with its report.
- [x] (2026-12-21, moved to X1) For each: `<name>.jpn` and `<name>.zho` have `take` lines each; every row id in
      `kept.parquet` is in each input row list; running the recipe again gives identical files.
- [x] (2026-12-21, moved to X1) Text unchanged: for the subset's rows, the exact pair hash of the written lines equals the
      hash `deduplicate` stored for the same row ids.

## Q. Docs (plan "Docs")

- [x] (2026-12-21, moved to X4) `dataset_preprocessing/README.md`: setup on the cluster (the three folders, the
      environments, the gated models), the commands and flags, the starting order of the steps,
      one step at a time, how to add a step directory, how to write filters and subset recipes,
      how to train on a subset, how to run the check against published annotations.
- [x] (2026-12-21, all seven step folders have one) A short `README.md` in each step directory is in place (F, G, H, K, N, O).
- [x] (2026-12-21, moved to X4) `decisions.md`: one entry once the design has held up on the full data (two-pass steps, row
      ids, the environments, plain YAML, one step at a time).
- [x] (2026-12-21, moved to X4) `plan.md`: measured numbers that replace estimates (rows per second, memory, what each filter
      removed) are written back; risks that were settled are marked.
- [x] (2026-12-21, the report rules were added on request) `CLAUDE.md`: no change unless the developer asks.
- [x] (2026-12-21, moved to X4) All tests pass; `todo.md` ticked; commit message presented.

## R. The filter explorer (first built as its own page; merged into the report page in S; replaced by the server in U)

Added 2026-12-15, built before G so that every later step has it from its first run.

- [x] A page for trying filters by hand: controls per column of every step with values; kept and
      dropped rows in total and per corpus; one condition alone exact, several together estimated
      with a margin; the rows cut or kept, sorted by any column; the settings as `keep:` lines.
- [x] Its data: a sample per corpus with weights, the extreme rows of every numeric column, the
      candidate thresholds with exact counts, exact histograms and value counts, the rows' text.
- [x] Its filtering logic kept apart from the code that draws, so it runs without a browser.

Result (2026-12-15, sandbox): 13 tests, 44 deliberate faults all caught. On all 27,415,580 rows of
`length_statistics`, written locally from the cluster's values (counts only): 31 MB, 15 s; one
condition alone equal to the true count (two tried); three combinations off by 15,841, 55,709 and
37,731 rows, each inside its margin. The same day the developer asked for one page, which is S;
`explorer.py`, `explorer_page.html` and `launch.sh explore` became `report_page.py`,
`report_page.html` and `launch.sh report`.

## S. One page: the report and the explorer merged (replaced by the server in U)

Asked for on 2026-12-15: one page; a click on a column shows its chart; the chart is interactive,
with rows of the data on the bar under the pointer; the configured filters are pre-selected.

- [x] `launch.sh report <yaml> [--rows <row list>]` writes `<work folder>/report/report.html` and
      `statistics.json` for the whole pipeline. `launch.sh explore` and the per-step
      `report <yaml> <step>` are gone; `filter` writes the row list and `filter.yaml` only.
- [x] `core/report.py` keeps the statistics, the chart pictures and what a step adds;
      `core/report_page.py` and `core/report_page.html` are the page.
- [x] The page opens with the conditions of the filters in the pipeline yaml set: all of them by
      default, one of them or none from a list. A relative condition is shown as the threshold it
      resolves to; a filter's thresholds are always stops of the sliders; what the page cannot show
      of a filter is said.
- [x] A click on a column, or moving one of its controls, shows that column: what it is, its
      quantiles or value counts, and its chart.
- [x] The chart: bars with exact counts, grey outside the column's condition, thresholds drawn,
      optional logarithmic height. With the pointer on a bar: its range, its count, and four rows of
      the data from it. Drawn by the page's own code (no chart library).
- [x] Counts are exact whenever at most one condition cuts rows (so the page opens on `basic` with
      the exact number), estimated with a margin otherwise.
- [x] `report.sample_rows` in the pipeline yaml is the size of the page's sample (100,000); 0 writes
      a page with no row and no text.
- [x] A step's `report_sections` are shown below the page's own parts, as the step wrote them.
- [x] `CLAUDE.md` "Dataset preprocessing reports" and the plan's §7 describe the one page.

Result (2026-12-15, sandbox):
- 108 tests pass, standalone and under pytest: `test_report_page.py` 20, `test_report.py` 6 (the
  statistics and chart pictures; the tests of the old static page went with it). The tests that run
  the page need `node` and say so when they are skipped.
- Mutation checks: 77 deliberate faults in `report_page.py` and in the page's scripts; all make a
  test fail. Four slipped through at first and got new checks (a step that filters in its own
  way; two filters on the same threshold; the order of the rows shown for a bar; the logarithmic
  heights).
- A real mistake found by a test: asking for zero extreme rows crashed. Fixed.
- Two of my hand-computed expectations were wrong and were corrected; the code was right each time.
- On the real data, written locally from the cluster's values (counts only): 32 MB, about 30 s;
  103,561 sampled rows, 3,956 from the extremes. The page opens on `length_statistics/basic` with
  the exact count: 27,161,053 rows kept, 254,527 cut. Run outside a browser on the real file:
  column clicks show 58, 60 and 2 bars; a bar under the pointer shows its exact count and 4 rows.
- Decided while building: the chart is drawn by the page's own code and not by Plotly, which would
  put a 4.5 MB library into the repo or the environment; the report is one page per pipeline, not
  per step; "rows outside the chart" counts rows outside its bars.

### Done when
- [x] `test_report_page.py`, on made-up rows with hand-computed values: the sample and its weights,
      the extreme rows, the candidate thresholds and counts, the configured filters as conditions
      (relative, whole-number rounding, left out), `statistics.json`, a step's sections, no text
      with `report.sample_rows: 0`, text with `</script>` in it.
- [x] The page's logic run with node: the kept rows equal those of the pipeline's own filter; the
      starting conditions keep exactly the rows the configured filters keep (each alone, and all
      together as the intersection of their row lists); estimates and margin against hand-computed
      numbers; the bars of a chart and the rows shown for each; the `keep:` lines pasted into a
      pipeline give the same row list.
- [x] The whole page run outside a browser against stand-ins for its elements: it opens with the
      filters set and the sliders in place; a preset is changed; controls are moved; a column is
      clicked; the pointer is put on a bar and taken off.
- [x] `test_end_to_end.py` through `launch.sh`: `report` on all rows and on a row list; the page's
      starting threshold equals the one the real filter resolved to, and written into a filter it
      keeps the same rows.
- [x] Sandbox, on the real data (counts only): the numbers in the result above.
- [x] (2026-12-21) Not verifiable in the sandbox until a browser is installed: how the page looks and feels (the
      layout, the chart, the box at the pointer, a slider with 1,200 stops). The developer opens
      `data/preprocess_work/wmt25_jpn-zho/report/report.html` and reports what is wrong.
- [x] (2026-12-21) On the cluster: `$launch report $pipeline` runs as a job and `sync.sh` pulls the page.

## T. The report page: datasets to select, and conditions that act on each other (kept in U, now counted on all rows)

Asked for on 2026-12-15, after the first look at the merged page: say where the sampled rows come
from; every filter acts on the others, so that a change to one shows in what the others have left,
and the cut rows follow; datasets can be selected, all selected on opening.

- [x] The exact counts are held per corpus (`report_page.py`): rows at or below and below every
      candidate threshold, the histogram and the rows outside it, the counts of a flag's and a
      label's values, the rows with a value.
- [x] Datasets: one tick box per corpus, all ticked on opening, buttons for all and none. Counts,
      charts and rows are about the selected datasets. One condition stays exact for any choice,
      in total and per dataset.
- [x] Interplay: a column's chart shows the rows that the conditions on the other columns keep.
      Each bar is drawn as all its rows (pale) and, over that, the part the others keep (blue, or
      grey where the column's own condition cuts it). Exact when no other condition cuts rows;
      otherwise the bar's exact count times the share of its sampled rows that pass, and the chart
      says so.
- [x] A small chart of this kind in every column's box, all redrawn on every change; the box also
      says how many rows its condition cuts of those the others keep.
- [x] Rows: cut rows say which conditions cut them; a third choice lists the rows that only the
      column of the chart cuts; the rows are sorted by the column of the chart unless another is
      chosen. Rows of datasets that are not selected are not listed.
- [x] The pointer on a bar: its exact count, what the other conditions keep of it, and rows the bar
      shows (kept by the others, in a selected dataset).
- [x] The top of the page says where its rows come from: how many drawn at random, the minimum per
      dataset, how many more from the extremes.
- [x] The two panes fill the window below the header whatever its height.
- [x] Plan §7 and "Left for later" (a filter server, asked about and not decided), `CLAUDE.md`.

Result (2026-12-15, sandbox):
- 111 tests pass, standalone and under pytest; `test_report_page.py` has 23 (three new: datasets,
  interplay on made-up rows, bars estimated from hand-made sample weights).
- Mutation checks: 93 deliberate faults in `report_page.py` and in the page's two scripts. 92 make
  a test fail. One changes nothing: counting values that are not numbers per corpus gives the same
  counts, because they sort after every threshold. Of the 77 faults of group S, the 61 whose code
  did not change are still caught; the other 16 are replaced by faults in the new code.
- One of my hand-computed expectations was wrong (label counts per corpus) and was corrected; the
  code was right.
- A slip found on the real page and fixed: a condition that cuts no row was said to cut "about 0"
  rows of what the others keep. It now says nothing, and a test checks it.
- On the real data (counts only, against counts made on all 27,415,580 rows with numpy): 32 MB,
  31 s; 20 datasets have rows. Opens with 27,161,053 kept, exact. One condition without the
  largest dataset: 14,758,138 kept, equal to the true count; one condition on a dataset of 226
  rows: 224, equal. Three conditions: 25,534,691 estimated against 25,511,052 true (margin
  ±38,407). The estimated part of the bars: with `basic` (chart of the source length, 58 bars) and
  with three conditions (chart of the target length, 59 bars), every bar of 1,000 rows or more is
  within 1 % of its true count, the median bar within 0.1 %.

### Done when
- [x] On made-up rows with hand-computed values: the counts per corpus (numbers, flags, labels,
      rows without a value); they sum to the counts over all rows.
- [x] With one corpus selected, the page's kept rows equal those the pipeline's own filter keeps in
      that corpus; one condition is exact per corpus; a condition that cuts nothing in the selected
      corpus is not counted as cutting; no corpus selected is said and lists no row.
- [x] Interplay by hand on the ten made-up rows: the bars of a number, a flag and a label under
      conditions on other columns; the rows shown for a bar; what each condition cuts of the rows
      the other keeps; which conditions cut a row.
- [x] The estimate by hand on hand-made sample weights (two corpora, one fully sampled): a bar
      with sampled rows, a bar without any, one corpus alone, two cutting conditions.
- [x] The whole page against stand-ins for its elements: datasets ticked and unticked, the buttons
      all and none, the small charts' heights, the large chart's two heights per bar, the pointer
      on a bar, the three kinds of row lists, the note on where the rows come from.
- [x] A control: with no condition, every small chart's kept part is as tall as its bars.
- [x] Sandbox, on the real data: the numbers in the result above, against counts on all rows.
- [x] (2026-12-21) Not verifiable in the sandbox (no browser): how the page looks and feels, above all the
      small charts in the boxes, the row of dataset tick boxes, and whether redrawing while a
      slider is dragged is smooth with 107,517 rows. The developer opens
      `data/preprocess_work/wmt25_jpn-zho/report/report.html` and reports what is wrong.
- [x] (2026-12-21) On the cluster (J1.11): `$launch report $pipeline` runs as a job and `sync.sh` pulls the page.

## U. The report server: a page per step, answered from all rows (§7)

Asked for on 2026-12-15: a small FastAPI backend that filters all rows, with a plain JavaScript
page in front of it, run where the reports are looked at; room for the statistics later steps
will add; each step gets its own page. It replaces the page with a sample inside it (R, S, T): its
controls, charts and row tables stay, its sampling, weights and estimates are gone, and so is the
copy of the filter rules in JavaScript.

- [x] `core/report_engine.py`: a step's columns for all rows in memory; conditions applied with
      the pipeline's `filtering.passes_condition`; rows kept and cut in all and per dataset; per
      column the rows of every bar and those the other columns' conditions keep, what its
      condition keeps alone, cuts at each end and cuts after the others; the first rows of a kind
      sorted by a column, with their text; rows of a bar; quantiles among the rows the other
      conditions keep; the `keep:` lines.
- [x] A page per step: the step's columns, those of other steps that its filters use, and one
      other step's columns on request. The rows of a page are those of a row list: `all`, or the
      input of the step's filters; any row list that exists can be chosen.
- [x] `core/report_server.py` (FastAPI, uvicorn): the index of the steps, `/step/<step>`, and what
      the page asks (`describe`, `evaluate`, `rows`, `bar`, `quantiles`). It answers this machine
      only unless `--host` is given; no interface description is served; no row goes to its output.
- [x] `core/report_page.html`: the page asks the server after every change (once the controls have
      been still for a moment; an answer to an older question is dropped) and draws. A moved
      control shows at once; the numbers follow.
- [x] `launch.sh serve <pipeline yaml> [--host <address>] [--port <number>]`: not a job. It says
      what to install when the environment was made before the server's two packages were added.
- [x] `launch.sh report` (the job) now writes `statistics.json` and `sections.json` (what each step
      adds through `report_sections`, shown at the end of its page); `core/report_page.py` and
      its sampled page are removed. `report.sample_rows` is again the sample rows per group of a
      step's own section (20).
- [x] `core/environment.yaml`: fastapi 0.115.14 and uvicorn 0.34.3.
- [x] `dataset_preprocessing_output/sync.sh` pulls the shard text too (4.4 GB): the pages need it
      to show rows.
- [x] Plan §7, §5, §10, "Left for later", R15, the tests list; `CLAUDE.md`.

Result (2026-12-15, sandbox):
- 117 tests pass, standalone and under pytest: `test_report_engine.py` 18, `test_report_server.py`
  9, `test_report.py` 8 (two new, for the job). The tests that run the page need `node`, and the
  server's tests its two packages; each says so when it is skipped.
- Mutation checks: 139 deliberate faults in the engine, the server, the page and the job. All
  make a test fail (133 by an assertion, 6 by an error the fault raises inside a test). Three
  slipped through at first and got new checks: a row without a value whose filler would pass (a
  whole number, a flag), the cut at one end when another condition cuts a row on the threshold,
  and which bars are grey under "at least".
- Three of my hand-computed expectations were wrong and were corrected (rows without a quality
  score in two lists, the number of grey bars); the code was right each time.
- A slip found by a test: the server printed its address only when its output was a terminal.
- On the real data (counts and timings only): the numbers in plan §7. Every count equals the one
  made with numpy on all rows.

### Done when
- [x] On the ten made-up rows, by hand: what a page holds (columns, slider stops, bars, datasets,
      row lists), the configured filters as conditions (relative ones on the page's rows, whole
      numbers rounded, what is left out), what the other columns show under a condition, datasets,
      a row list as the page's rows, rows sorted either way with their text, the rows of a bar,
      quantiles, a label with more than 30 values, the bars of a number against numpy's histogram.
- [x] Against the pipeline: the rows the engine keeps equal those of the pipeline's own filter for
      each configured filter, and the page's `keep:` lines pasted into a filter give the same
      rows, also with rows without a value.
- [x] Controls: with no condition every bar keeps all its rows; a column's own condition does not
      change its bars or its quantiles; the same state gives the same rows of a bar every time.
- [x] The server over HTTP: its answers equal the engine's; an unknown step, column or row list
      is refused with what is wrong (400), a malformed request too (422); `launch.sh serve`
      starts it, and it prints no row.
- [x] The page with node against a running server: it opens with the step's filters set and the
      sliders in place; a preset is changed; sliders, choices and tick boxes are moved; datasets
      are ticked; a column is clicked; the pointer is put on a bar and taken off; row lists and
      another step's columns are chosen; a step without values and a work folder without text.
- [x] Sandbox, on the real data: counts equal those made on all rows; a change takes 0.02 to
      0.11 s.
- [x] (2026-12-21) Not verifiable in the sandbox (no browser): how the pages look and feel. The server runs in
      the sandbox on port 8000; the developer publishes the port and reports what is wrong.
- [x] (2026-12-21) On the cluster (J1.11): `$launch report $pipeline` as a job; `sync.sh`; then
      `launch.sh serve` on the pulled folder.

## V. The report pages: a standard rows table, and charts that outliers do not squeeze (§7)

The developer's review of the served pages (2026-12-15): the table of the rows that are cut had no
way to see more rows, and should be a standard web table; length, ratio and the like were
"seriously warped by extreme outliers": bin the outliers or let the chart follow the data as it
shrinks, whichever is friendlier. Both are done: the outliers go into a bar at each end, and the
chart covers the rows the other conditions keep.

- [x] The rows table: a click on a heading sorts by that column, a second turns the order round,
      "row" is the rows' own order; a pager above and below (first, previous, next, last, a page
      number to type, 25 / 50 / 100 / 200 rows a page) goes through all rows. A change of a
      condition, a dataset, the kind of rows or the column of the chart goes back to the first
      page. The page asks the server for one page at a time (`offset`, `limit`).
- [x] Engine: a page near the start is found without sorting all rows; further pages sort all
      once and keep the order for the next pages of the same state.
- [x] Fine bins per number (about 4,000, of equal width, the 0.01 % most extreme values at each end
      in a bin below and one above); a chart's bars are whole fine bins over the central 98 % of
      the rows the other conditions keep, with a bar at each end for the rest.
- [x] Every bar carries three exact counts: all rows, those the other conditions keep, those all
      keep. The page draws them pale, grey and blue (it no longer guesses which bars a threshold
      cuts); the box at the pointer says them.
- [x] The bars at the ends: labelled with where they start, cut at the height of the tallest bar
      and carrying their count; the note of the column says what they hold.
- [x] Sliders over the chart's range (the developer's review, 2026-12-15: outliers warped the sliders
      too): whole numbers of the range, or round steps about as fine as the fine bins; thresholds
      that are set are stops too; "any" at each end. Conditions are held as values, not positions.
- [x] The number in view has wide sliders under its chart, lined up with its bars, tied to those
      of its box.
- [x] Plan §7, `CLAUDE.md`.
- [x] The developer's macOS environment is now in `core/env`. The sandbox tests run in a scratch
      copy with a Linux environment built from the same `core/environment.yaml`.

Result (2026-12-15, sandbox):
- 121 tests pass, standalone and under pytest: `test_report_engine.py` 20 (new: the fine bins,
  the bars of a chart, rows page by page), `test_report_server.py` 11 (new: paging through 60
  rows in the page; the sliders' stops and the wide sliders).
- The sliders and the wide sliders were built as a prototype (no tests run in between, at the
  developer's request) and tested at the end. Building their test showed that decimal stops fell
  on values like 3.0011; they are now round steps. No fault checks were run on this last part.
- Mutation checks: 74 deliberate faults in the new code; all make a test fail (72 by an
  assertion). Ten slipped through at first and got new checks (among them: the bars starting
  earlier at the end of the fine bins, a bar at an end that is not cut at the top, the box at the
  pointer asking for one fine bin of a wider bar, a change of a condition that kept the page). Of
  group U's 139 faults, the 115 whose code is unchanged are still all caught.
- A slip found by a test: the labels of the end bars were written into the chart unescaped (`<`).
- Five of my hand-computed expectations were wrong and were corrected; the code was right each time.
- On the real data (counts only): the numbers in plan §7.

### Done when
- [x] On made-up numbers, by hand: the fine bins (edges, the bin of a value on an edge, values that
      are not numbers, numpy's histogram on the same edges, whole numbers with a wide range); the
      bars of a chart (the central 98 %, the bars at the ends and their counts, every row in one
      bar, the zoom when the others keep fewer rows, no end bar when it would be empty, equal widths
      at the end of the fine bins).
- [x] On the ten made-up rows: three counts per bar under conditions on the column and on others;
      the chart of a row list and of one dataset; the rows of a bar of several fine bins.
- [x] Pages of rows: every page in order equals the whole list cut in pages, with and without
      sorting all rows; from the last without a column; never more than a page.
- [x] The page with node against a server: headings sort and turn the order round, "row", paging
      by button, by number (past the last: the last), by page size, back to the first page on a
      heading or a column; the bars' three heights; an end bar cut at the top with its count and
      label; the axis without labels that collide with those of the end bars.
- [x] Sandbox, on the real data: the charts' ranges and end bars, a page 100,000 rows in, the
      timings in plan §7.
- [x] (2026-12-21) Not verifiable in the sandbox (no browser): how the table and the charts look. The developer
      opens the pages and reports what is wrong.

## W. A filter condition on the dataset (plan "Left for later")

Asked about on 2026-12-15: can the pipeline's filters filter by dataset? Not yet: a filter's `keep:`
conditions name step columns only, and the page's dataset tick boxes change what is looked at,
not the `keep:` lines. Option 1 of the answer was chosen for the todo: drop or keep whole datasets.

- [x] (2026-12-21, superseded by W2) `core/filtering.py`: a condition may name `corpus` (no step prefix) with `in` or `not_in` and
      a list of corpus names; the default filter reads it from the table's corpus column. A row
      always has a corpus, so `missing` does not apply to it.
- [x] (2026-12-21, superseded by W2) `core/config.py`: a corpus condition is checked at load time: `in` or `not_in` only, and every
      name is a corpus of the pipeline's `files` (a typo is an error, not an empty filter).
- [x] (2026-12-21, superseded by W2) `filter.yaml` records the condition like any other; `status` compares it like any other.
- [x] (2026-12-21, superseded by W2) The report page: when some datasets are not ticked, the `keep:` lines gain
      `{column: corpus, in: [...]}` (or `not_in`, whichever lists fewer names); a configured
      filter's corpus condition ticks the datasets when the page opens on it.
- [x] (2026-12-21, superseded by W2) README of the step and plan §4 ("filters"): the corpus condition, with php and the title
      corpora as the example.

### W2. Built another way on 2026-12-17: a step of its own

Asked for on 2026-12-17: leave datasets out by `file_id`, as a step's filter. Built as the step
`dataset_selection`, with no change to the core, the engine or the page. The items above (a
`corpus` condition in every filter, written by the page's dataset tick boxes) are not built; they
stay open in case the tick boxes should print `keep:` lines.

- [x] `steps/dataset_selection/step.py`: the column `dataset` (the corpus of the row's file); the
      filter setting `exclude_file_ids` becomes the condition "`dataset` is one of the others"
      through `Step.filter_conditions`. A value that is not a `file_id` of `files:` and a list that
      leaves out every dataset stop the filter.
- [x] `conf/wmt25_jpn-zho.yaml`: the step is the first one, with the filter `selected`
      (`exclude_file_ids: []`). Asked for on 2026-12-17: the selection comes first and is the input
      of `deduplicate` and of `deduplicate/exact_pair`; recomputing `deduplicate` is accepted.
- [x] `steps/deduplicate/step.py`: copies are counted among the rows of the step's input, not among
      all ingested rows. `counted_rows.json` in the step's folder names the row list the stored
      counts were made among; with another input `compute` stops before submitting (and the job
      stops too) and says to remove the step's folder. Values without that file count as made among
      all rows. Rows outside the input (`--rows`) are refused.
- [x] READMEs of both steps and of the pipeline: the order, and what to run after a change of the
      selection.
- [x] Asked for on 2026-12-17: the `deduplicate` filter as strict as possible. `exact_pair` is
      replaced by `strict` in the yaml: no earlier row with the same source or the same target, and
      no held-out line, all as loose text. `length_statistics/basic` reads `deduplicate/strict`.
      What it removes is not measured (the step's README has what is known). The tests still name
      `exact_pair` and are stale.
- [x] Asked for on 2026-12-17 ("update the defaults you think are valid", for a training set of
      under a million rows): `selected` leaves out the files 11 to 20 (titles, software strings,
      scripture: 3,393,865 rows); a second `length_statistics` filter `strict` reads `basic`
      (minimum and maximum length, ratio, non-letter share, matching numbers and brackets, repeated
      runs), and `language_id/jpn_cmn` reads it. Starting values, to be tried on the report pages.
- [x] (2026-12-21, moved to X3) `steps/dataset_selection/test_step.py`: not written (2026-12-17: code only).

**Result (2026-12-17).** The pipeline yaml loads with the step, and on four made-up row ids the
column and the condition come out as expected (file ids 15, 19 and 20 left out: 18 corpora stay;
an unknown id, a string and a list of every id each stop with a message). A check on seven made-up
rows in three corpora, the first left out: its rows get no `deduplicate` value, a pair that is also
in the first corpus has 0 earlier copies in the second, `exact_pair` keeps 3 of 5 rows, and after
the selection was changed both the check before a launch and the job stop. No test file, the
existing tests were not run (those of `deduplicate` may be stale), nothing run on the sample or
the data.

### W3. The report page, asked for on 2026-12-17

- [x] A dataset without rows in the page's row list (a filter left it out) is not ticked and cannot
      be; "all" ticks the others; the count beside it is of the datasets with rows.
- [x] "with the columns of" (one other step's columns on a page) is removed from the page, the
      server and the engine. A page still holds the columns of other steps that its filters name.
- [x] The rows box offers only the step's input and the inputs of its filters, since the step has
      values for no other rows: `all` only when the step was asked for all rows. The page opens on
      the filters' input when they share one, else on the step's input.
- [x] (2026-12-21, moved to X3) `core/test_report_engine.py`, `core/test_report_server.py` and the page harness still expect
      the other-step option and the old list of row lists: not updated, not run.

**Result (2026-12-17).** The page's script parses and the server module imports. On the made-up
three-corpus pipeline the `deduplicate` page offers `dataset_selection/selected` alone and opens on
it; the `dataset_selection` page offers `all`. Not looked at in a browser.

### W4. Several steps on a report page, asked for on 2026-12-17

- [x] Every step of the pipeline has a tick box on a step's page. A ticked step's columns and
      configured filters are added to the page (`also` in the page's requests, `?with=` in the
      address); the page's own step is always ticked, a step without values cannot be.
- [x] The page is built again in place: the columns that stay keep their conditions, the columns
      of an added step get those of its filters (the tighter threshold wins on a shared column),
      unticked datasets stay unticked.
- [x] The page opens on the row list of the most restricted ticked step: of the row lists the
      steps' own pages open on, the one with the fewest rows (`StepPage.default_rows`). The rows
      box offers the inputs of the ticked steps and of their filters; `all` only when every ticked
      step was asked for all rows. A chosen row list stays while it is still offered.
- [x] A column whose name two ticked steps share is called `<step>.<column>` in the rows table, the
      chart and the pointer's box.
- [x] The rows that fail a column's conditions are taken from a kept state with the same
      conditions on that column, so a change of one control goes through one column.
- [x] **Taken back on 2026-12-21 (the developer's decision): the page writes one `keep:` list
      again, over the columns of every ticked step, as `<step>.<column>` (`keep_lines`).** What was
      built: the conditions are written as one filter entry per step, to paste under that step's
      `filters:`: a name to fill in, `input:` the page's row list, the conditions on the step's own
      columns, and `missing: drop` when a row of the page has no value in one of them
      (`filter_entries`, in place of one `keep:` list over the columns of every step).
- [x] (2026-12-21, moved to X3) `core/test_report_engine.py`, `core/test_report_server.py` and the page harness: not updated
      and not run (`describe` now gives `steps` as `{name, has_values}`, and `also`; the steps in
      the header are tick boxes; `yaml` is the filter entries).

**Result (2026-12-17).** Tried once with node on the ten made-up rows (two steps, the second
filtering the first one's row list): ticking the second step adds its columns and filter and moves
the page to that row list, unticking goes back, a slider set before the tick stays. Not looked at
in a browser, not run on the data. The filter entries of a page with two steps (one without
values for two rows) were pasted under their steps and run: together they keep the page's rows.

### Done when (W4)
- [x] (2026-12-21, moved to X3) Engine, on made-up rows with two steps whose filters follow each other: the kept rows of the
      page with both steps equal those of the pipeline's two filters; `default_rows` is the row
      list with the fewest rows; a step without values is refused with its name.
- [x] (2026-12-21, moved to X3) Page, with node: a tick adds the step's columns and conditions and keeps a slider that was
      moved; an untick removes them; the rows box and the address follow.
- [x] (2026-12-21, moved to X5) On the full data (your machine): a change of one control with every scored step ticked is
      timed on the widest row list, and the memory of the server is looked at. Not measured.

### Done when (W2)
- [x] (2026-12-21, moved to X3) On made-up rows in three corpora: the column holds each row's corpus; `exclude_file_ids`
      keeps exactly the rows of the other files, alone and with a `keep:` condition; `[]` keeps
      every row; an unknown file id fails with its value in the message.
- [x] (2026-12-21, moved to X3) `deduplicate` on made-up rows in three corpora with one left out: the counts equal those of
      the same rows ingested without that corpus; the left-out rows have no value; a changed
      selection stops `compute` with the folder to remove in the message; values without
      `counted_rows.json` pass when the input holds every row and stop when it does not.
- [x] (2026-12-21, moved to X3) The step's page opens on `selected` with the left-out datasets not ticked among the values
      of `dataset` (the page test with node).
- [x] (2026-12-21) Cluster: `compute` and `filter` on the real data; the rows kept per dataset equal the
      report's rows per dataset for the files that stay, and 0 for the others. With
      `exclude_file_ids: []`, `compute deduplicate` finds nothing to do and `exact_pair` keeps the
      26,728,041 rows it kept on 2026-12-15.

### Done when
- [x] (2026-12-21, superseded by W2) On made-up rows in two corpora: `in` and `not_in` keep exactly the rows of the named corpora,
      alone and with a condition on a column; an unknown corpus name fails at load time with its
      name in the message.
- [x] (2026-12-21, superseded by W2) The page's `keep:` lines for a selection of datasets, pasted into a filter, keep the rows
      the page counts; a configured corpus condition opens with the same datasets ticked.
- [x] (2026-12-21, superseded by W2) Cluster (J2 or later): a filter that drops php and the title corpora on the real data;
      its counts per corpus equal those of the report page.

## X. What is left (2026-12-21)

The open work of the feature, taken one subgroup at a time. Commit subject:
`17_dataset_preprocessing-X<n>: <summary>`.

### X1. Export: training files from a filter's rows (was I, and P's subsets; plan §8)

- [x] Scope and name, decided by the developer on 2026-12-21: the rows of one row list written as
      they are, with no recipe (no `sort_by`, `pool`, `take`, `method`, `seed`) and no report of
      its own; the command is `export`, and `subset` goes.
- [x] `core/export.py`, called by `launch.sh export <pipeline yaml> <row list>`: writes
      `exports/<step>.<filter name>/<step>.<filter name>.jpn` and `.zho` (text unchanged, in the
      order of the ingest) and `export.yaml` (row list, digest, rows per corpus, checksums; written
      last). A carriage return inside a row stops it with the row's id. **Written, not run.**
- [x] `core/runner.py`: the `export` command as a single CPU job; refused while a filter in the row
      list's chain of inputs is not up to date (`filters_not_up_to_date`); `status` lists the
      exports and whether their row list changed since. **Written, not run.**
- [x] `subset` removed: the command, `subsets/<name>` as a row-list name (config, rows, store), the
      store's subset paths, `conf/subsets/`.
- [x] README "Training files (`export`)", with the dataset yaml example; plan §8 rewritten.
- [ ] **(cluster)** The first export, of the row list that X2 ends with.

#### Done when (X1)
- [x] (2026-12-21) `core/test_export.py` on made-up rows, against values worked out by hand (written and run
      with X3; 6 tests):
  - the two files hold exactly the text of the row list's rows, in the order of the ingest, for a
    row list that spans two shards and has no row in a third; `export.yaml` has the rows per corpus;
  - a second run gives the same two checksums;
  - a carriage return in one side stops it with that row's id and leaves no `export.yaml`;
  - `export` is refused when the row list's filter has other parameters in the yaml than it ran
    with, and when a filter before it was run again with another threshold; it passes once the
    filters were run again in the order the message gives;
  - `status` shows the export up to date, out of date after its filter kept other rows, and "not
    finished" for a folder without `export.yaml`.
- [ ] On the cluster: `wc -l` of both files equals the rows `status` shows for the filter;
      `sha256sum` of both equals `export.yaml`; a second export gives the same checksums.
- [ ] Text unchanged, on the cluster: the exact pair hash of the written lines equals the
      `pair_exact` hash that `deduplicate` stored for the same row ids.
- [ ] A training run reads the files: a `DRYRUN=1 bash egs/launch.sh sft <experiment yaml>` with
      the dataset yaml composes, and the first log lines of a short run show as many training rows
      as `export.yaml` has.

### X2. Filters on the model scores (was M's filter)

The chain of filters ends at `language_id/jpn_cmn`. `cometkiwi22/upper_half` is the plan's example
and was never run; `labse_similarity`, `laser_similarity`, `cometkiwi23_xl`, `xcomet_xl` and
`xcomet_xxl` have no filter.

- [ ] The developer's thresholds from the report pages go into the pipeline yaml: the filter
      entries the pages write, pasted under their steps, each with its `input:`.
- [ ] **(cluster)** `launch.sh filter` for each, in the order of their inputs; `status`.
- [ ] The row list that the export takes is named in X1's recipe.

#### Done when (X2)
- [ ] `status` shows every new filter up to date, with no stale filter before it in the chain.
- [ ] The rows each filter keeps equal the count its report page showed for the same conditions
      on the same row list (the pages count on all rows); the counts are noted.

### X3. Tests left out while the code was written (was W2, W3, W4)

- [x] (2026-12-21) The tests that the removal of `subsets/<name>` broke (X1; not updated, not run): the
      made-up pipeline of `core/testing_support.py` (a filter input `subsets/pool`), and the lines
      of `test_config.py`, `test_rows.py`, `test_store.py` and `test_report.py` that name a subset.
- [x] (2026-12-21) `core/test_export.py` (X1's "Done when").
- [x] (2026-12-21) `steps/dataset_selection/test_step.py`, on made-up rows in three corpora: the column holds
      each row's corpus; `exclude_file_ids` keeps exactly the rows of the other files, alone and
      with a `keep:` condition; `[]` keeps every row; an unknown file id fails with its value in
      the message.
- [x] (2026-12-21) `deduplicate` on made-up rows in three corpora with one left out: the counts equal those of
      the same rows ingested without that corpus; the left-out rows have no value; a changed
      selection stops `compute` with the folder to remove in the message; values without
      `counted_rows.json` pass when the input holds every row and stop when it does not.
- [x] (2026-12-21) `core/test_report_engine.py`, `core/test_report_server.py` and the page harness brought up to
      the pages as they are: no other-step option, the row lists a page offers (W3); `describe`
      gives `steps` as `{name, has_values}` and `also`, the steps in the header are tick boxes,
      `yaml` is one `keep:` list over the columns of every ticked step (W4).
- [x] (2026-12-21) Engine, on made-up rows with two steps whose filters follow each other: the kept rows of the
      page with both steps equal those of the pipeline's two filters; `default_rows` is the row
      list with the fewest rows; a step without values is refused with its name.
- [x] (2026-12-21) Page, with node: a tick adds the step's columns and conditions and keeps a slider that was
      moved; an untick removes them; the rows box and the address follow; a step's page opens on
      `selected` with the left-out datasets not ticked among the values of `dataset`.

#### Done when (X3)
- [x] (2026-12-21) Every test file of `core/`, `steps/` and `tools/` passes in the Linux environment of the
      sandbox, and the number of tests per file is noted here: 167 tests in 21 files.
      `core/`: config 9, end_to_end 6, export 6, filter 10, ingest 13, report 8, report_engine 11,
      report_lengths 11, report_server 7, rows 6, runner 18, scoring 4, store 11.
      `steps/`: comet_quality 7, dataset_selection 3, deduplicate 9, labse_similarity 5,
      language_id 11, laser_similarity 4, length_statistics 4. `tools/`: compare_sample_with_full 4.
      The controls with a real model skip themselves in the sandbox; they run on the cluster.
- [x] (2026-12-21) Each new test fails when the behaviour it checks is broken on purpose (one change per test,
      taken back afterwards): 31 changes on a scratch copy, each caught. Export 7 (target written from
      the source, rows reversed, no stop on a carriage return, an old record left, a count off by one,
      an empty and a foreign row list accepted), runner 4, store 1, `dataset_selection` 3,
      `deduplicate` 4, engine 6, page 6 (a tick adds nothing, a moved slider lost, an added step's
      filters not set, the rows box ignored, a step without values tickable, the address without the
      ticked steps).

### X4. Docs (was Q)

- [x] (2026-12-21) `dataset_preprocessing/README.md`: read once more against the code after X3 (the export's
      section was written in X1). Rewritten shorter, as the developer asked: install with the check
      of a new environment, the models, use (the commands in order), filters, export, report pages,
      adding a step, tests. The seven step READMEs have the same form: install, use, columns,
      filters, report page, limits, tests.
- [x] (2026-12-21) `plan.md` (a new "As built" section holds the counts and speeds; GPU memory was not recorded): measured numbers that replace estimates (rows per second and GPU memory per model
      in R2, what each filter removed); risks that were settled are marked; §9 (the check against
      published annotations) and the `corpus` filter condition are marked as not built, with
      `dataset_selection` named in the condition's place.
- [x] (2026-12-21) `plan.md`: the passages that still speak of subsets (the decisions at the top, "Build order",
      "Left for later", the risks, "Tests", "Docs") and the `wmt24_jpn-zho_annotations.yaml` line
      of the folder tree.
- [x] (2026-12-21) `decisions.md`: one entry now that the design has held up on the full data (two-pass steps,
      row ids, the environments, plain YAML, one step at a time).
- [x] (2026-12-21) Commit message presented.

#### Done when (X4)
- [x] (2026-12-21) Every command the README gives for the export composes with `DRYRUN=1`: run in the sandbox
      against the pulled work folder, which was left unchanged. `export ... language_id/jpn_cmn`
      prints its sbatch command; `export ... xcomet_xxl/roughly_one_million` is refused there with
      "Run its filter first", as it should be before X2's filters are run on the cluster.
- [x] (2026-12-21) No number in `plan.md` is still marked as an estimate where a run measured it. Left as
      estimates, since no run recorded them: the GPU memory per model (R2) and the size of the
      model environments on disk (R16).

### X5. Dropped on 2026-12-21 (the developer's decision)

- [x] (2026-12-21, dropped) R17, counts only, on an existing run's `test0.pred.trg`: whether today's models already
      write Traditional characters (`grep -c -E '這|們|說|對|麼|沒' <file>` against
      `grep -c -E '这|们|说|对|么|没' <file>`).
- [x] (2026-12-21, dropped) Half precision against full precision on a few thousand rows of one shard: the scores agree
      to three significant figures (the plan's claim from [Zouhar24]); the largest difference is
      noted. The control in `comet_quality/test_step.py` compares them on 16 made-up pairs.
- [x] (2026-12-21, dropped) The report page on the full data (the developer's machine): a change of one control with
      every scored step ticked is timed on the widest row list, and the memory of the server is
      looked at.
