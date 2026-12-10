# 17_dataset_preprocessing — todo

Generated from `plan.md` (state of 2026-12-09: design agreed, defaults confirmed). Section numbers
(§) and risks (R) refer to the plan. Groups are ordered by dependency:

- A to E build the core and can only be done in that order;
- F, G, H (the CPU steps) each need A to E; I (subsets) needs one of them;
- J runs the CPU steps on the cluster: J1 (ingest and `length_statistics`) needs A to F, J2 needs G to I;
  K (COMET) needs J's row lists for its full run only;
- L (the check) needs K's environment; M needs K and L; N and O need E and add to L; P needs M to O;
- Q (docs) closes the feature.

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
- **Code is written and tested in the sandbox** (no GPU): the tests, the `fake_score` step, and
  the CPU steps on the sample with `LOCAL=1 SAMPLE=1`. Nothing produced there is a result.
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
- [ ] Not verifiable in the sandbox, checked in J1 (items J1.5, J1.9, J1.10): the sbatch array
      itself, the use of the environment in `job.sh` on the cluster (including whether a `module
      load` is needed, which would go into `local_setting.sh`), and requeue.
- [ ] Not verifiable in the sandbox, checked in K: the wait for a usable GPU.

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
- [ ] The developer opens the sample's report once (J1.6, on the cluster's copy of the sample).
- [ ] Not verifiable in the sandbox, checked in J1 (J1.11): the step on all 27.4M rows on the
      cluster, where the identical pairs must come to 254,527 (measured ahead on the raw files).

## G. `deduplicate` (§4, R5, evidence 3.2 and A5)

- [ ] Pass 1: nine 64-bit hashes per row (pair, source, target × `exact`, `normalised`, `loose`),
      with a hash that is the same on every machine (`hashlib.blake2b`, 8 bytes; not Python's
      `hash`). The pair is the source, a line break, the target.
  - `normalised`: NFKC, whitespace collapsed, case folded.
  - `loose`: normalised, then every digit replaced by 0 and punctuation, symbols, control
    characters and whitespace removed.
- [ ] Pass 2, its own `filter`: groups the input rows by one hash and keeps rows of each group.
  - `match` (`pair` | `source` | `target`), `text` (`exact` | `normalised` | `loose`), `keep_per_group` (N),
    `rank_by` (none: file order; or a column such as `cometkiwi22.score`), `missing: drop`.
  - `exclude_heldout`: file pairs under `$HFMT_PREPROCESS_HELDOUT_DIR`; drops rows whose source or
    target equals a held-out line.
- [ ] Pipeline yaml entry with the default filter `exact_pair`: `match: pair, text: exact, keep_per_group: 1`
      and `exclude_heldout` listing WMT24++ (`wmt24pp/wmt24pp.ja`, `.zh`) and the WMT24 test set
      (`wmt_devsets/txt/wmttest2024.ja-zh.ja`, `.zh`).
- [ ] Report additions: group-size distribution, duplicate share per corpus, a corpus-by-corpus
      table of shared pairs, how many more rows `normalised` and `loose` would remove, held-out
      matches per corpus, and sample groups (the largest `loose` groups first).
- [ ] `README.md`: the parameters, one-sided de-duplication by score as an example, and that
      `exclude_heldout` finds whole-segment copies only.

### Done when
- [ ] `test_step.py`: the three text levels on made-up lines; the hashes of fixed made-up lines
      equal values written in the test (so they are the same on every machine); `match`, `text`,
      `keep_per_group`; `rank_by` keeps the best-scored rows; a missing score stops the filter and
      `missing: drop` drops the row; held-out matches on either side.
- [ ] Sandbox: `LOCAL=1 SAMPLE=1` compute, report and `exact_pair` filter run.

## H. `language_id` (§4, R4, R17, evidence 3.3 and A2 to A4)

- [ ] GlotLID v4 `model.bin` from `cis-lmu/glotlid`, loaded with `fasttext-turbo`, full label set.
      The download location is a setting, so the cluster jobs do not each download it.
- [ ] Copy OpenCC's `TSCharacters.txt` and `STCharacters.txt` into the step directory with the
      Apache 2.0 notice, and build from them the two sets: characters that are only Traditional
      and characters that are only Simplified.
- [ ] Columns per side (`source_`, `target_`): `label`, `label_probability`, `kana_characters`,
      `han_characters`.
- [ ] Target script columns: `target_traditional_only_characters`,
      `target_simplified_only_characters`, `target_script` (`traditional` when the first count is
      larger, `simplified` when the second is, `undetermined` when equal).
- [ ] The `include_traditional` filter setting: `false` drops rows whose `target_script` is
      `traditional`; undetermined rows are kept either way.
- [ ] Pipeline yaml entry with the filter `jpn_cmn`: `source_label` equals `jpn_Jpan`,
      `target_label` equals `cmn_Hani`, `target_kana_characters` equals 0, `include_traditional:
      false`.
- [ ] Report additions: label shares per corpus for each side; rows where the label and the
      character counts disagree; the probability distributions by line length; per corpus the rows
      the filter removes, the rows `include_traditional: false` removes, and the source rows
      without kana.
- [ ] `README.md`: the columns, the filter, the stricter conditions that need no code (kana
      required in the source, a probability threshold).

### Done when
- [ ] `test_step.py`: character counts; `target_script` on made-up Simplified, Traditional, mixed
      and shared-character lines; `include_traditional` on and off.
- [ ] Control with the model: made-up Japanese and Chinese lines get `jpn_Jpan` and `cmn_Hani`.
- [ ] Sandbox: `LOCAL=1 SAMPLE=1` compute, report and `jpn_cmn` filter run; lines per second noted.

## I. Subsets (§8, R8, R10, R18)

- [ ] `core/subset.py`, called by `launch.sh subset <pipeline yaml> <subset yaml>`:
  - recipe: `name`, `rows` (intersection of row lists), `sort_by` (one column, optional), `pool`,
    `take`, `method` (`top` | `random`), `seed`;
  - a row without a value in `sort_by` stops it, unless told to drop;
  - writes `subsets/<name>/<name>.jpn` and `.zho` (text unchanged, in row order), `kept.parquet`,
    a copy of the recipe, and a report.
- [ ] Subset report: the default report on the kept rows, composition per corpus against the input,
      and the source and target lengths against the WMT25 test paragraphs (median 37 characters,
      90th percentile 223).
- [ ] `conf/subsets/`: example recipes at 10k, 100k and 1M from one pool.
- [ ] A subset is usable as input: `compute <yaml> <step> --rows subsets/<name>`.

### Done when
- [ ] `test_subset.py`: intersection of row lists, sort, pool, `top` and `random`, the same seed
      gives the same rows, the output files are line-aligned.
- [ ] Sandbox: the three CPU steps, their filters and a subset run end to end with
      `LOCAL=1 SAMPLE=1`.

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
- [ ] **J1.1 (cluster)** `cp dataset_preprocessing/local_setting.sh.example dataset_preprocessing/local_setting.sh`
      and set `HFMT_PREPROCESS_RAW_DIR` and `HFMT_PREPROCESS_WORK_DIR` (the held-out folder is not
      needed until G). Then `bash dataset_preprocessing/install.sh cpu`, from a shell in which `conda`
      works (`command -v conda` prints something; `source install/path.sh` makes it so). Note
      whether a C++ compiler was needed (fasttext-turbo), and any error.
- [ ] **J1.2 (cluster)** The tests in that environment, on the login node (seconds; made-up data):
      ```bash
      for test in dataset_preprocessing/core/test_*.py dataset_preprocessing/steps/*/test_step.py \
                  dataset_preprocessing/tools/test_*.py; do $python $test 2>&1 | tail -1; done
      ```
      Expected, in the loop's order: 9, 7, 10, 13, 8, 6, 18, 11 passed for the eight core files, then
      4 and 4: 90 in all.

The sample (the same 29,225 rows as in the sandbox: the seed is fixed)
- [ ] **J1.3 (cluster)** `SAMPLE=1 DRYRUN=1 $launch ingest $pipeline` prints one `sbatch --chdir=<repo>
      --partition=cpu ...` line and writes nothing.
- [ ] **J1.4 (cluster)** `SAMPLE=1 $launch ingest $pipeline`, then, when the job has ended,
      `SAMPLE=1 $launch status $pipeline` and `cut -f2,5 $work/wmt25_jpn-zho_sample/shards/files.tsv`.
- [ ] **J1.5 (cluster)** `SAMPLE=1 $launch compute $pipeline length_statistics` (an array of 6 tasks),
      then `SAMPLE=1 $launch status $pipeline`.
- [ ] **J1.6 (cluster)** `SAMPLE=1 $launch report $pipeline length_statistics` and
      `SAMPLE=1 $launch filter $pipeline length_statistics basic`, then status. Open
      `$work/wmt25_jpn-zho_sample/steps/length_statistics/filters/basic/report/report.html` once.
- [ ] **J1.7 (cluster)** `sacct -j <job ids> --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode` for
      the four launches above.

The full data
- [ ] **J1.8 (cluster)** `$launch ingest $pipeline`; when it has ended, `$launch status $pipeline`,
      `cut -f2,5 $work/wmt25_jpn-zho/shards/files.tsv`, `du -sh $work/wmt25_jpn-zho/shards`, and the
      job's `Elapsed` and `MaxRSS` from `sacct`.
- [ ] **J1.9 (cluster)** `$launch compute $pipeline length_statistics` (8 tasks). While it runs, cancel
      one task: `scancel <job id>_3`. When the others have ended: `$launch status $pipeline`, then the
      same `compute` command again, then status once more.
- [ ] **J1.10 (cluster)** Optional, during a compute: `scontrol requeue <job id>_<task>`. The task's log
      then shows a second `job.sh:` line with `restart 1`, and the shards it had done are skipped.
- [ ] **J1.11 (cluster)** `$launch report $pipeline length_statistics`. The developer reads the report.
      The flag counts without opening it:
      ```bash
      $python -c "import json,sys; s=json.load(open(sys.argv[1])); [print(k.split('.')[1], v['counts']) for k,v in s['columns'].items() if v.get('kind')=='flag']" \
          $work/wmt25_jpn-zho/steps/length_statistics/report/statistics.json
      ```
- [ ] **J1.12 (cluster)** The developer decides whether `basic` stays as it is or gets a length, ratio or
      junk rule (README of the step), then `$launch filter $pipeline length_statistics basic` and status.
- [ ] **J1.13 (cluster)** `$python dataset_preprocessing/tools/compare_sample_with_full.py $pipeline length_statistics`
- [ ] **J1.14 (cluster)** `time $launch status $pipeline` and `time DRYRUN=1 $launch compute $pipeline length_statistics`.

#### Done when (J1)
- [ ] J1.1: the environment installs; `$python -m pip freeze` shows the five pinned versions (PyYAML
      6.0.4, numpy 2.5.5, pyarrow 26.0.1, matplotlib 3.11.2, fasttext-turbo 0.1.1). Whether
      a compiler was needed is written into the plan.
- [ ] J1.2: 90 tests pass on the cluster (x86_64; the sandbox is aarch64).
- [ ] J1.4: the sample has **29,225 rows in 6 shards**, and `files.tsv` shows these line counts
      (total 27,415,580), in this order: 1,625; 15,982; 18,098; 4,602,328; 83,892; 1,325,674;
      12,403,136; 4,280,695; 1,267,153; 23,132; 124,260; 12,472; 118,258; 68,952; 12,214; 50; 34;
      226; 1,661,283; 1,396,116; 0.
- [ ] J1.5 to J1.7, Slurm mechanics: the array ran 6 tasks in the CPU environment (no `module load`
      was needed, or the line is now in `local_setting.sh`), every task `COMPLETED`, one log per task
      in `steps/length_statistics/logs/`, status shows `6 done, 0 stale, 0 failed, 0 pending`.
- [ ] J1.6, the same numbers as in the sandbox: `basic` keeps **28,890 of 29,225**; the report shows
      335 identical pairs and 0 empty sides. The developer has opened the report.
- [ ] J1.8: **27,415,580 rows in 110 shards**; the same 21 line counts; the ingest's time, memory
      and the shards' size are noted.
- [ ] J1.9, resume: after the `scancel`, status shows pending shards and `0 failed`; the second
      launch lists only those shards in its plan; afterwards `110 done` and
      `27,415,580 of 27,415,580 input rows have a value`. The rows per second is noted.
- [ ] J1.11: `source_equals_target` is true for **254,527** rows (measured ahead on the raw files).
      The number of rows with an empty side is noted (not measured ahead).
- [ ] J1.12: `basic` exists on the full data, status shows it up to date, its row count is noted.
- [ ] J1.13, row identity: the tool prints `SAME` for all 29,225 sampled rows and 11 columns.
- [ ] J1.14: the two times are noted (group E measured seconds on made-up rows only).
- [ ] With J1.5, J1.9 and J1.10 done, E's open item (the sbatch array, the environment in `job.sh`,
      requeue) and F's two open items are ticked. The wait for a usable GPU stays open until K.

### J2. `deduplicate`, `language_id`, subsets (after G, H and I)

- [ ] **(cluster)** `HFMT_PREPROCESS_HELDOUT_DIR` in `local_setting.sh`.
- [ ] **(cluster)** `SAMPLE=1`: compute, report and filter of `deduplicate` and of `language_id`.
- [ ] **(cluster)** `deduplicate`: compute, report. Developer decides `match` and `text` (compare
      with the counts measured ahead in §4) and runs the filter. Note the held-out matches, and the
      filter's time and memory on all rows (estimated, not measured, in the plan).
- [ ] **(cluster)** `language_id`: compute, report. Developer decides the filter (kana in the
      source, a probability threshold, `include_traditional`) and runs it.
- [ ] Developer decides from the three reports what happens to the title corpora (wikititles,
      xlent) before GPU time is spent on them.
- [ ] R17 check, counts only, on an existing run's `test0.pred.trg`: whether today's models already
      write Traditional characters (the two `grep -c` commands in the plan).
- [ ] Optional practice (evidence N9): read 100 sample rows per corpus from the reports, if a
      reader of the languages is available.

#### Done when (J2)
- [ ] Row identity again, with hashes: `compare_sample_with_full.py $pipeline deduplicate language_id`
      prints `SAME`.
- [ ] The reports' counts against those measured ahead on the raw files (plan §4, evidence A3). A
      difference is explained before going on:
  - repeated exact pairs: 687,540 rows removed (before held-out matches); `normalised` about
    857,211 and `loose` about 2,601,772 (the earlier script's normalisation may differ slightly);
  - target rows with kana: 136,051; source rows without kana: 2,488,211;
  - Traditional targets: at least 1,018,333 rows (the earlier count was a lower bound).
- [ ] The three filters exist on the full data, `status` shows them up to date with no failed or
      stale shards, and the number of rows in all three is noted.
- [ ] The row list that the first GPU steps will take as input is fixed in the pipeline yaml.

## K. `comet_quality` (§4, R1, R2, R3, R6, evidence 3.4)

### K1. Length statistics in the quality steps' reports (core, testable without a model)
- [ ] One function in the core report code, used by `comet_quality`, `laser_similarity` and
      `labse_similarity`; it reads the lengths and the ratio from `length_statistics` for the same
      rows and leaves the section out with a note when they are missing.
- [ ] Score by length band, by source length and by target length: rows, share of rows, mean,
      median, 10th and 90th percentile; a chart of the median with the 10th to 90th range.
      `length_bands` default edges 10, 20, 40, 80, 160, 320.
- [ ] Spearman correlation of the score with source length, target length and the ratio, over all
      rows and per corpus.
- [ ] When a filter ran: per band the rows in and the share kept; median and 90th percentile of
      source and target length for the input, kept and dropped rows.
- [ ] Threshold table: one more column, the median source length of the rows each threshold keeps.

### K2. The step
- [ ] `steps/comet_quality/environment.yaml`: `unbabel-comet` pinned to an exact version, with the
      Python, torch and `transformers<5` it needs; includes `core/requirements.txt`.
- [ ] `step.py`, parameterised by `model:`; source as `src`, target as `mt`; one `predict` call per
      shard; only the score is kept from xCOMET's output.
- [ ] Half precision by default on GPU; the precision is part of the fingerprint. Confirm the
      option's name in the pinned version.
- [ ] `input_tokens` and `input_truncated`: the pair's length in the model's tokens, and whether
      COMET cuts it, using COMET's own test and the limit read from the loaded model. Check in the
      pinned version that the order is target then source and the cut is at the end (read on
      GitHub, not yet run).
- [ ] Report additions: K1, and the share of truncated rows in total, per corpus and per length
      band.
- [ ] Pipeline yaml entries for `cometkiwi22` (`Unbabel/wmt22-cometkiwi-da`), `cometkiwi23_xl`,
      `xcomet_xl`, `xcomet_xxl`, each with its `slurm` block; none runs until launched by name.
- [ ] `README.md`: the columns, the checkpoints, the gated-model setup, the length statistics.

### K3. On the cluster
- [ ] **(cluster)** The developer accepts the four checkpoints' licences and makes a token available
      to jobs (R3).
- [ ] **(cluster)** `install.sh comet_quality`.
- [ ] **(cluster)** `LIMIT_SHARDS=1 compute <yaml> cometkiwi22` (a100 or `--gres gpu:l40s:1`):
  - the model loads; rows per second and GPU memory noted; `status` projects the full run;
  - control: made-up correct pairs score above deliberately mismatched ones;
  - `input_truncated` is true for a made-up pair longer than the input and false for a short one;
  - I9: on rows whose two sides are identical, how the scores compare with the rest (counts and
    quantiles only).

### Done when
- [ ] `test_report.py` additions: bands, per-band statistics and Spearman against hand-computed
      values on a made-up table (`fake_score`), kept share per band, the section left out when the
      lengths are missing.
- [ ] On the cluster, `steps/comet_quality/test_step.py` with made-up sentences: correct pairs
      score above mismatched ones; `input_truncated` is true exactly for the pair that COMET's own
      tokenised input shows as cut.
- [ ] Half precision against full precision on a few thousand rows of the pilot shard: the scores
      agree to three significant figures (the plan's claim from [Zouhar24]); the largest difference
      is noted.
- [ ] The pilot ran on a GPU through `job.sh` (environment used by path; the worker's log shows
      the GPU wait passing, on the first try or after a retry), and
      its report shows the length statistics and the truncation share.
- [ ] Rows per second and GPU memory are written into the plan's R2.

## L. The check against published human annotations (§9, R6; build item 8)

- [ ] `tools/prepare_wmt24_annotations.py`: reads `mqm_generalMT2024_jazh.tsv` (public, from
      `github.com/google/wmt-mqm-human-evaluation`) and writes a raw folder with one line-aligned
      file pair (source, translation; error-span markers removed) and `human_scores.tsv` (per line:
      system, document, segment, score). Score: minor 1, major 5, minor punctuation 0.1,
      non-translation 25.
- [ ] `conf/wmt24_jpn-zho_annotations.yaml`: a second pipeline over that folder with the quality
      steps only, each with `input: all`.
- [ ] `tools/quality_model_check.py <that yaml>`: per model, written to `quality_model_check.md`
      and `.json` in that pipeline's work folder:
  - pairwise accuracy over pairs of translations of one source segment whose human scores differ;
  - the same per length band of the source;
  - among translations with no error: mean score per length band and its Spearman correlation
    with length.
- [ ] **(cluster)** Prepare, ingest (8,400 rows, one shard), `compute` for `cometkiwi22`,
      `cometkiwi23_xl`, `xcomet_xl`, `xcomet_xxl`, then the check. Note for each larger model
      whether it loads, its GPU memory in half precision and its rows per second (R2).
- [ ] Developer reads the table: which larger models order ja→zh better than `cometkiwi22`.

### Done when
- [ ] Tests: the prepare script on a made-up annotation file (weights, markers removed, one line per
      translation); pairwise accuracy against a hand-computed value.
- [ ] The prepared files against the counts measured ahead (evidence A4): 8,400 lines, 560 source
      segments with 15 translations each, 4,224 translations with a human score of zero.
- [ ] Self-checks of `quality_model_check.py` on the real file: the human score used as if it were
      a model gives an accuracy of 1.0, and a column of random numbers gives about 0.5.
- [ ] The check's table exists for the four COMET checkpoints, with 8,400 rows scored by each.

## M. `cometkiwi22` on the full data (build item 9)

- [ ] **(cluster)** `compute <yaml> cometkiwi22` on the rows kept by the CPU steps' filters
      (`array_tasks: 4`). `status` until done; resume with the same command after a time limit.
- [ ] **(cluster)** `report <yaml> cometkiwi22`. Developer reads the score distribution per corpus,
      the score by length band and the truncation share, and decides the first filter (a relative
      cut).
- [ ] One-sided de-duplication by score is now usable: an example filter
      `match: source, keep_per_group: 3, rank_by: cometkiwi22.score` in the yaml, run if the developer wants it.

### Done when
- [ ] Every input row has a score: `status` shows full coverage and no failed or stale shards.
- [ ] The pilot shard's rows were skipped, not scored again (its marker's row count and time are
      unchanged apart from the rows added).
- [ ] Rows per second over the full run are in line with the pilot; the report exists.

## N. `laser_similarity` (§4, R1, R7, evidence 3.5)

An initial pass, not a requirement: if the environment cannot be made to work, the group is closed
as dropped and nothing else changes.

- [ ] `steps/laser_similarity/environment.yaml`: `laser-encoders`, fairseq and a Python it imports
      on. Suspected, untested: Python 3.10 at most.
- [ ] `step.py`: `laser-encoders` embeddings of both sides, column `cosine`. Report additions: K1.
- [ ] Pipeline yaml entry, in both pipelines.
- [ ] **(cluster)** `install.sh laser_similarity`; the import works on the chosen Python.
- [ ] **(cluster)** Pilot shard: loads, rows per second, the made-up control.
- [ ] **(cluster)** Add its scores to the check (L) and rerun `quality_model_check.py`.
- [ ] **(cluster)** Full run on the same rows as `cometkiwi22`; report; developer reads it.

### Done when
- [ ] The pilot's control passed: made-up correct pairs score above mismatched ones.
- [ ] The step ran on all input rows (`status`: full coverage, no failed shards) and its column is
      in the check's table; or the group is marked dropped with the reason.

## O. `labse_similarity` (§4, R7, evidence 3.5)

- [ ] `steps/labse_similarity/environment.yaml`: `sentence-transformers` and torch.
- [ ] `step.py`: `sentence-transformers/LaBSE` embeddings of both sides, columns `cosine` and
      `input_truncated` (either side longer than the model's 256 tokens). Report additions: K1 and
      the truncation share.
- [ ] Pipeline yaml entry, in both pipelines. No default threshold.
- [ ] **(cluster)** `install.sh labse_similarity`.
- [ ] **(cluster)** Pilot shard: loads, rows per second, the made-up control, `input_truncated` on a
      made-up long line.
- [ ] **(cluster)** Add its scores to the check (L) and rerun `quality_model_check.py`.
- [ ] **(cluster)** Full run on the same rows as `cometkiwi22`; report; developer reads it against
      the published cut-offs (0.5 to 0.7), keeping in mind that the JParaCrawl Chinese rows were
      already cut at 0.7.

### Done when
- [ ] The pilot's control passed, and `input_truncated` is true only for the made-up long line.
- [ ] The step ran on all input rows (`status`: full coverage, no failed shards) and its column is
      in the check's table.

## P. The larger models and the first subsets (build item 12, R2, R8, R18)

- [ ] Developer decides, from the check (L) and the reports of M to O, which of `cometkiwi23_xl`,
      `xcomet_xl` and `xcomet_xxl` to run, and on which rows.
- [ ] **(cluster)** For each chosen model: pilot shard, then `compute <yaml> <step> --rows <row
      list>` (`xcomet_xxl` on a100 or l40s); report.
- [ ] **(cluster)** First subsets from one pool at 10k, 100k and 1M; their reports show the
      composition per corpus and the lengths against the test set.
- [ ] Worth comparing in the first subsets (developer's choice): `loose` against `exact`
      de-duplication, and one-sided de-duplication by score.
- [ ] A dataset yaml example listing a subset's two files as `data.train` (absolute paths), for
      the README. The training comparison itself, including the base model without fine-tuning, is
      outside this feature.

### Done when
- [ ] At least one subset exists at each of the three sizes with its report.
- [ ] For each: `<name>.jpn` and `<name>.zho` have `take` lines each; every row id in
      `kept.parquet` is in each input row list; running the recipe again gives identical files.
- [ ] Text unchanged: for the subset's rows, the exact pair hash of the written lines equals the
      hash `deduplicate` stored for the same row ids.

## Q. Docs (plan "Docs")

- [ ] `dataset_preprocessing/README.md`: setup on the cluster (the three folders, the
      environments, the gated models), the commands and flags, the starting order of the steps,
      one step at a time, how to add a step directory, how to write filters and subset recipes,
      how to train on a subset, how to run the check against published annotations.
- [ ] A short `README.md` in each step directory is in place (F, G, H, K, N, O).
- [ ] `decisions.md`: one entry once the design has held up on the full data (two-pass steps, row
      ids, the environments, plain YAML, one step at a time).
- [ ] `plan.md`: measured numbers that replace estimates (rows per second, memory, what each filter
      removed) are written back; risks that were settled are marked.
- [ ] `CLAUDE.md`: no change unless the developer asks.
- [ ] All tests pass; `todo.md` ticked; commit message presented.
