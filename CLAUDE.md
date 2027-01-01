# CLAUDE.md

Guidance for working in **HFMT** ("HuggingFace Machine Translation"), a small collection
of research scripts for machine translation and cross-lingual NLP. It is a thin, opinionated
layer over 🤗 Transformers, `trl`, `peft`, and `bitsandbytes`, targeting an academic
GPU-cluster workflow (SGE/`qsub`, SLURM/`sbatch`) with experiments organized as reproducible
recipes. Upstream: `kevinduh/hfmt`.

## Data confidentiality (must read)

**The dataset is proprietary. Dataset content MUST NOT be pushed to Weights & Biases.**
This applies to source/target sentences, prompts built from them, and model
hypotheses/translations — anything derived from the data.

- **W&B is the hard boundary.** It uploads to an external service, so only
  **aggregate, non-reversible metrics** (BLEU/CHRF/TER/ROUGE scores, loss, step counts)
  may be logged there. Never send sample text, tables, or artifacts containing examples
  to W&B.
- **Local files and logs are fine.** Writing example text to disk (prediction dumps like
  `*.pred`, `test<i>.pred.trg`) or to local `logging`/`print` output (e.g. "Decoded
  predictions…", batch-inspection dumps) is allowed — those stay on the machine. Keep
  them out of version control.
- **Config may be logged to W&B** because it holds only hyperparameters, data *paths*, and
  the instruction string — never data content. The Hydra SFT path logs the resolved config
  to `wandb.config`; keep it data-free and leave `WANDB_LOG_MODEL=false` (no model artifacts).
- **Keep W&B console capture off** (`WANDB_CONSOLE=off`, `wandb.Settings(console="off")`): by
  default W&B uploads the run's stdout/stderr as `output.log`, and our local logs contain
  example text. Any new W&B entry point must turn it off too.
- **verl logs to W&B by default** (`trainer.logger=["console","wandb"]`). Set `trainer.logger` explicitly in every verl run,
  `["console"]` for tests, and keep `trainer.log_val_generations=0`: above 0 it uploads validation prompts and outputs.
  verl doesn't turn console capture off; the verl envs' `modules.sh` does (`WANDB_CONSOLE=off`), and it reaches verl's Ray
  processes (checked with made-up text, job 1501830). `hfmt/rl_translation.py` never names `wandb` in `trainer.logger`: it opens
  the run itself, with our privacy settings.
- When adding or changing code, check every W&B call against this rule before running it,
  and make sure nothing data-bearing is routed to W&B (directly or via `report_to`).

## Project structure

```
hfmt/
├── hfmt/                    # Python entry-point scripts (not yet a package)
│   ├── sft_translation.py   # decoder-only MT SFT (qlora/lora/full) — Hydra-driven (@hydra.main)
│   ├── cpt_monotext_bitext.py  # continued pre-training on monotext + bitext (packed raw text, no decoding) — Hydra-driven
│   ├── train_seq2seq.py     # encoder-decoder MT training (Marian, M2M100, NLLB; scratch or pretrained) — Hydra-driven
│   ├── seq2seq_model.py     # what is specific to encoder-decoder families: launch checks, languages, load, encode, decode
│   ├── train_common.py      # training steps shared by SFT, CPT and seq2seq (W&B, model + PEFT, args, train/resume, save model/)
│   ├── inf_translation.py   # MT inference, decoder-only or seq2seq (trained run or downloaded checkpoint) — Hydra-driven
│   ├── merge_model.py       # merge a run's lora/qlora adapter into model_merged/ (launch.sh merge)
│   ├── mt_model.py          # model loading, prompting (CHAT_TEMPLATE_KWARGS), decoding, scoring shared by SFT + inference
│   ├── hydra_config.py      # typed Hydra config schema (ConfigStore): types only, no defaults
│   ├── grid.py              # login-node checks + job folders for egs/launch.sh (sft/cpt/train_seq2seq grid, inf, merge)
│   ├── decode_summarization.py  # zero/few-shot summarization
│   └── test_grid.py  test_mt_model.py  test_sft_translation.py  test_cpt_monotext_bitext.py  test_seq2seq_model.py   # standalone tests
├── conf/                    # base config.yaml + groups train/ peft/ decode/ cpt/ seq2seq/; never experiments
├── analysis/run_sacrebleu.py    # standalone BLEU/CHRF/TER + vocab-overlap scorer
├── install/                 # install_env.sh <name> installs a conda env; path.sh activates $HFMT_ENV
│   └── envs/<name>/         # definition of one env: requirements.lock (every version), check.py, modules.sh, ...
├── env/<name>/              # the installed conda envs (gitignored)
├── egs/                     # recipes; launch.sh <sft|cpt|train_seq2seq|inf|merge> <yaml> launches the Hydra workflow
│   ├── launch.sh            # launcher (sbatch array, LOCAL=1 or DRYRUN=1) for training, inference, merging
│   ├── job.sh               # one job of a launch: job.sh <sft|cpt|train_seq2seq[_resume]|inf|merge> <folders...>
│   ├── data/                # example bitext, YAML/JSONL manifests
│   ├── mmtc/<src>-<trg>/    # SFT experiments, dataset.yaml, local_setting.sh (untracked);
│   │                        #   outputs/<run_name>[-<idx>]/ (gitignored)
│   ├── synlrl/<src>-eng/    # SFT + CPT examples (Tiny Aya, tuk/shn/ewe-eng) sharing synlrl/dataset.yaml (- ../dataset)
│   ├── tedtalks/de-en/      # seq2seq examples (OpusMT scratch/fine-tune, M2M100, NLLB) on TED de-en
│   ├── summarization/       # shell recipes for the command-line entry point decode_summarization.py
├── rl_conf/  rl_egs/        # RL with verl (hfmt/rl_*.py): own config, launch.sh/job.sh and env, see "RL with verl" below
├── tools/                   # gpu_free.sh, run_on_free_gpu.sh (pick the freest GPU type),
│                            #   inspect_model.py <checkpoint> (module names, LoRA candidates, memory estimate, prompt overhead),
│                            #   run_status.py <outputs dir> (training + inference states and scores, fix commands,
│                            #     failed checks: known-bad log warnings, model/ dev-score mismatch, deletable checkpoints,
│                            #     experiment yamls not launched yet; prints only, unless --delete-checkpoints) + its test
├── outputs/                 # direct (non-launch.sh) Hydra run outputs (gitignored)
└── wandb/                   # local W&B logs (gitignored)
```

## Key conventions

- **Configuration (Hydra)** — for the `sft_translation.py`/`inf_translation.py` workflow
  (features 08-11). **The schema (`hfmt/hydra_config.py`) holds types only, no default values;
  defaults live in yaml only:** `conf/config.yaml` (defaults list + project-wide `env`, `slurm`,
  `wandb`, `inf_name`), `conf/<group>/<option>.yaml` for the groups `train` (schedules; `default` is the
  default), `peft` (`peft.mode` plus `peft.lora.{r,alpha,dropout,target_modules}`
  and `peft.quant`; `target_modules` is a list of exact module names, found with
  `tools/inspect_model.py <checkpoint>`) and `decode`, or the experiment folder. Don't enumerate
  the options in docs: each option file's header comment says what it is for (`ls conf/*/`), and
  README "Running SFT experiments" is the one place that lists them. A key no yaml sets fails
  before launch. Every schema field must be read by code (or, for the optional
  `data.data_root/src/trg`, by `dataset.yaml`).
  An experiment is a yaml in `egs/<dataset>/<src>-<trg>/` whose defaults start with `- config`
  and a dataset yaml (`- dataset`, the `dataset.yaml` next to it, or e.g. `- ../dataset` for one shared
  by several pair folders: `data_root`, `src`, `trg`, split file lists), then `override <group>: <option>`
  lines; it sets `run_name`, `checkpoint` and `instruction`.
  `data_root` comes from `$HFMT_DATA_ROOT`, set in the folder's untracked `local_setting.sh`
  (copy `local_setting.sh.example`); a dataset yaml may instead list absolute paths. Launch with
  `bash egs/launch.sh sft egs/mmtc/fr-en/sft_lora.yaml [overrides]` from a login node; e.g.
  `peft.lora.r=16`, `peft=lora_default`, `train=midrun`, `slurm.gres=gpu:l40s:1`. Avoid
  `+key`/`~key` overrides: they add or delete keys and so bypass the schema. See README "Running
  SFT experiments" (how to use it) and `decisions.md` (why it is this way).
- **Experiment file headers stay short** — the comment at the top of an experiment yaml (and of a
  `conf/` option file) is a simple, high-level description of what it is for, 1 or 2 sentences, e.g.
  `# This experiment is for running a LoRA sweep across Qwen3.5-2B on mmtc fr-en.` Don't add verbose
  headers: no rationale, results from earlier runs, memory or disk budgets, or launch commands. That
  detail belongs in the feature's `plan.md`, an `analysis/` summary, `decisions.md` or the README.
- **Launch path (no submitit)** — `hfmt/grid.py` expands the grid, composes and checks every
  job's config, and saves it fully resolved as `<run folder>/run_config.yaml` (+ `git_rev`);
  `egs/launch.sh sft` then submits one Slurm array of `egs/job.sh sft` (each job a plain single
  Hydra run of its saved config) and returns. `LOCAL=1` runs the jobs locally, `DRYRUN=1` prints the
  sbatch command. Run folders: `<output_root>/<run_name>` (1 job) or `<run_name>-<idx>` (grid);
  `output_root` defaults to `<experiment folder>/outputs`. No timestamps: an existing folder
  only warns. W&B run name = run folder name, group = `run_name`. Tasks starting together can race
  for GPUs (exclusive-process mode), so `job.sh` waits for its GPU before starting;
  every sbatch has `--requeue --open-mode=append`, and a requeued `sft` task resumes from its last
  checkpoint (Slurm requeues only after a node failure or preemption, never after a failed exit).
- **Run folder housekeeping** — finished runs may be moved into `<outputs>/complete/`
  (`tools/run_status.py` skips that folder unless it is passed itself). `run_status.py` lists the runs whose
  `checkpoint-*` folders may go (test scores written, training job not in squeue; `model/` alone is saved
  before test decoding; `complete/` included) and `--delete-checkpoints` deletes them after asking, so
  unfinished runs stay resumable. `trainer_state.json` and `model/training_info.yaml` hold what the
  checkpoints knew.
- **Resume (feature 12)** — `bash egs/launch.sh sft <run folder>/run_config.yaml [slurm.* overrides]`
  continues a cancelled run from its last checkpoint, in the same folder with the same config; only
  `slurm.*` may change. `grid.py` `main_resume` refuses finished, checkpoint-less and cut-off runs and
  prints `KIND=sft_resume`; `egs/job.sh sft_resume` sets `HFMT_SFT_RESUME=1`. To change a run, launch
  its experiment yaml with a new `run_name`. What is and isn't restored: README "Resume".
- **Inference** — `bash egs/launch.sh inf <yaml> [overrides]`, one model per call. A trained run's
  `run_config.yaml` decodes its `model/` into `<run folder>/inf/<inf_name>/`; an experiment yaml decodes
  its `checkpoint` zero-shot into `<output_root>/<run_name>/base_ckpt_inf/<inf_name>/`. `grid.py --inf`
  saves `inf_config.yaml` there; `run_config.yaml` is never changed; no W&B. `mt_model.decode_test_sets`
  writes `test<i>.pred.trg` + `scores.json` for both training's end-of-run decoding and inference, and
  the two are identical (training unwraps Accelerate's autocast wrapper first). Outputs, overrides and
  score keys: README "Inference".
- **Continued pre-training (feature 16_cpt)** — `bash egs/launch.sh cpt <yaml>`: an experiment with a
  `- cpt: <option>` default (`conf/cpt/`; its presence marks a CPT run in composed and saved configs)
  runs `hfmt/cpt_monotext_bitext.py`: raw text, no chat template, packed into `cpt.max_length` rows by
  TRL, from `data.monotext` and/or `data.train` (`cpt.bitext_format` separate|concat), mixed by
  `cpt.monotext_ratio`. `sft` and `cpt` launches refuse each other's configs, also on resume. CPT never
  decodes; `conf/train/` stays SFT-only: `hydra_config.CPT_FORCED_TRAIN` (packing, no completion-only
  loss, no dev decoding, eval_loss selection) is applied by `grid.py` before saving and again by the
  script. `model_dev_check` compares a fresh dev eval_loss. SFT ignores `data.monotext`, CPT `data.test`.
  Qwen3.5 leaks context across packed examples (use `cpt.packing_strategy=wrapped`); README "Continued
  pre-training (CPT)".
- **Seq2seq training (feature 20_seq2seq)** — `bash egs/launch.sh train_seq2seq <yaml>`: an experiment with a
  `- seq2seq: <option>` default (`conf/seq2seq/`, before the `override` lines; its presence marks a seq2seq run)
  runs `hfmt/train_seq2seq.py`: Marian (OpusMT), M2M100 or NLLB with the checkpoint's own tokenizer and
  architecture, `seq2seq.init` pretrained or scratch (random weights, seeded). The family comes from the
  checkpoint's `model_type` (`seq2seq_model.FAMILIES`), never a key; `grid.py` reads its `config.json` and checks
  the family's rules (languages, `max_length` within its positions) before launch. M2M100/NLLB need `src_lang` and
  `tgt_lang` (set on the tokenizer, and `forced_bos_token_id` on the model); Marian takes only a `tgt_lang` for
  multilingual checkpoints (a `>>tgt<<` prefix). `instruction` is unset for seq2seq and required for SFT/CPT
  (`check_config`). `mt_model` branches on `cfg.seq2seq` to load and on `is_encoder_decoder` to decode, so the
  callback, `decode_test_sets`, `inf`, `merge` and `run_status.py` serve both. The Trainer is transformers' own,
  with `seq2seq_model.collator` (M2M100/NLLB can't make decoder inputs from labels, which label smoothing takes
  out of the batch); `SEQ2SEQ_FORCED_TRAIN` turns off `packing` and `completion_only_loss`. No checks on peft
  combinations (the user's choice). README "Seq2seq training".
- **Merging / second SFT round** — `bash egs/launch.sh merge <run folder>/run_config.yaml` writes
  `<run folder>/model_merged/` for lora/qlora runs (qlora: onto the dequantized 4-bit base), usable as
  another experiment's `checkpoint`. A full fine-tune's `model/` is a checkpoint already. README
  "Merging and a second round of SFT".
- **RL with verl (feature 19_verl_setup)** — `bash rl_egs/launch.sh <data|score|train|inf> <yaml>`, separate from `egs/` and `conf/`; core
  code must not import `hfmt/rl_*.py`. `rl_config.py` (schema) and `rl_grid.py` (login-node checks, `rl_run_config.yaml`) are the
  counterparts of `hydra_config.py` and `grid.py`. `rl_translation.verl_settings` is the only place that knows verl's key names; a
  key verl doesn't have is an error. `rl_trainer.py` holds what we plug into verl: the dataset class,
  and a trainer subclass for dev scores, W&B, checkpoint choice, stopping on failed samples (verl only logs them) and a limit on DAPO's resampling (verl has none). verl's own
  W&B logger is never named in its config: the run is opened by `train_common.init_wandb`, with our privacy settings. Data goes
  through parquet files (`launch.sh data`), references may be missing. Optional difficulty filter: `launch.sh score`
  (a GPU job; numbers only), then `launch.sh data <yaml> filter=<option of rl_conf/filter/>`, both in `rl_data.py`. `rl_score_server.py` runs CometKiwi and GlotLID in the
  environments of `dataset_preprocessing/` (Unix socket; standard library only at its top, since three envs load it). The result is `model/` (full weights);
  `launch.sh inf <run folder>/rl_run_config.yaml` (`rl_grid.main_inf`) turns the run's config into an ordinary `inf_config.yaml` in
  `<run folder>/inf/<inf_name>/` and starts `egs/job.sh inf`. Tests: `test_rl_{grid,data,filter,rewards,score_server,translation}.py` in the core env, `test_rl_trainer.py` in the
  verl env. README "Reinforcement learning (RL) with verl".
- **Dev decoding and model saving** — the MT callback decodes dev + BLEU every
  `train.inference_callback_interval` evaluations (0 = never) and adds the scores to `log_history`;
  early stopping runs at every evaluation. At the end training saves `<run folder>/trainer_state.json`
  and `model/training_info.yaml` (the step `model/` holds, best metric and step, early stop, and
  `model_dev_check`: a fresh dev decode of the saved `model/` against the callback's BLEU at that
  step, within `DEV_SCORE_TOLERANCE`; a mismatch is logged, not fatal). For a full fine-tune the best
  checkpoint (the last one on resume) is loaded by `mt_model.load_checkpoint_weights`, because the
  Trainer's own reload loads nothing for Qwen3.5 and only warns (every full run before 2026-11-05 kept
  its last step; `decisions.md` 2026-11-05). `tools/run_status.py` reports mismatches and known-bad log
  warnings (`BAD_WARNINGS`). Details: README "Training".
- **Saved configs aren't backward compatible** — a run saved before a new required key was added
  fails `launch.sh inf`/`merge`'s checks (pass the key on the command line for `inf`), and one
  with a key the schema has since dropped fails with Hydra's struct error. Relaunch from the experiment yaml.
- **Parameter sweeps (two kinds of experiment)** — a single-run file has no grid (1 job); a
  `.sweep.yaml` carries its grid in `hydra.sweeper.params` and always runs all of it. Axes are
  leaf values or component files (`peft: lora_default,qlora_default`). Command-line comma
  lists add an axis on either kind; a single value pins one. `<run_name>.grid.txt` maps idx →
  values; change `run_name` when changing a grid's shape. `slurm.array_parallelism` caps
  concurrency.
- **Recipe-driven** (`egs/<task>/<lang-pair>/`) — the command-line entry point
  `decode_summarization.py` is driven by plain shell scripts in `egs/summarization/` that source
  `install/path.sh`, set shell vars, and call the script with arguments. They need `HFMT_ROOT` exported (`egs/launch.sh` derives it itself).
- **Pinned conda envs (feature 18_multi_env)** for reproducibility — the HF training APIs change often.
  Transformers comes from pip, at the version in the env's `requirements.lock`. A run's env is the config key
  `env` (default in `conf/config.yaml`; override in an experiment yaml or with `env=<name>`; not sweepable):
  `grid.py` refuses one that isn't installed, and `job.sh` activates the one in the run's saved config. The
  shell recipes set `HFMT_ENV` themselves; `path.sh` has no default. Never change an installed env: fix its
  definition, remove `env/<name>/` and install again, or add a definition under a new name. A checkout with
  installed envs can't be moved. `dataset_preprocessing/` has its own envs and installer.
- **Data** = sentence-aligned parallel text (`.src`/`.trg`), listed per split (SFT: in the
  experiment's `dataset.yaml`; other recipes: a YAML manifest) and loaded via
  `datasets.load_dataset("text", ...)`. Summarization uses JSONL (`text`/`summary`).
- **Prompting**: seq2seq models get the source as their tokenizer encodes it, without instruction (Marian's
  `>>tgt<<` prefix aside). Causal-LM prompts are one user turn,
  `mt_model.format_input_prompt` (`instruction`, a newline, the source), rendered with the checkpoint's
  `apply_chat_template`. Every render (training via TRL's per-example `chat_template_kwargs` column, dev
  and test decoding, inference, `tools/inspect_model.py`) passes `mt_model.CHAT_TEMPLATE_KWARGS`
  (`enable_thinking=False`): Qwen3.5-4B's template thinks by default (0.8B/2B don't), and templates
  without the variable (Gemma) ignore it. The generation prompt must be a token prefix of prompt + reply:
  TRL's "Mismatch between tokenized prompt" warning in a training log means a checkpoint's template
  breaks that (`tools/run_status.py` flags it). The `SFTTrainer` gets `processing_class=tokenizer` so
  TRL doesn't load the VL processor Qwen3.5/Gemma 3 ship and switch to its multimodal path.
- **Tracking/metrics**: W&B (`WANDB_PROJECT="hfmt"`); `sacrebleu` (BLEU/CHRF/TER), ROUGE.

## Tools and commands

- Run scripts with `python`/`python3` in an env of `install/envs/`: install it once with
  `bash install/install_env.sh hfmt-core-tfmr-5.18`, activate it from the repo root with
  `export HFMT_ENV=hfmt-core-tfmr-5.18; source install/path.sh`.
- Tests are standalone scripts (pytest isn't in the env; they also run under pytest). After a
  change to `grid.py`, the schema, `conf/`, the experiment yamls or `run_status.py`, run the two that
  need no torch: `HFMT_ROOT=$(pwd) python hfmt/test_grid.py` and `python tools/test_run_status.py`.
  `python hfmt/test_mt_model.py` and `python hfmt/test_sft_translation.py` need torch (cluster env),
  `python hfmt/test_seq2seq_model.py` a GPU and the three seq2seq checkpoints;
  `python hfmt/test_cpt_monotext_bitext.py` needs only `datasets`.
- Format with `black`, lint with `pylint`/`flake8`.
- Follow PEP 8, write docstrings, use type hints, keep functions focused.

## Experiment analysis

When asked to analyze an experiment, archive the analysis under `analysis/` in a directory
named for the current date (`analysis/<YYYY-MM-DD>/`; if one already exists for today, add a
short suffix so distinct analyses don't clobber each other, e.g. `analysis/2026-10-08_mmtc_fr-en_sft1/`).
Into that directory:

- **Copy** the `wandb_export.json` (or other source export) being analyzed, so the inputs are
  preserved alongside the findings.
- **Write** a markdown file (e.g. `summary.md`) summarizing the results: what the runs were, the
  sweep axes, a results table, and the key findings/recommendations.

Keep these the same data-confidentiality rules as everywhere else — summaries hold only
aggregate metrics and config (hyperparameters, data *paths*, instruction string), never dataset
content or model hypotheses.

## Dataset preprocessing reports

The report of a pipeline has two parts. `bash dataset_preprocessing/launch.sh report <pipeline yaml>`
is a job on the cluster: it writes `<work folder>/report/statistics.json` (numbers only) and
`sections.json` (what each step adds through `report_sections`). `launch.sh serve <pipeline yaml>`
runs where the reports are looked at, on the pulled work folder: a FastAPI server
(`core/report_server.py`) with **one page per step** (`core/report_page.html`), answered from all
rows by `core/report_engine.py`. The pages are read by someone choosing thresholds who has not read
the code. They, and every section a step adds, meet these expectations:

- **A page per step, to read and to try filters.** Controls for every column of the step (sliders,
  choices), the numbers and a chart of the column that is clicked, the rows a setting cuts, and the
  settings as `keep:` lines. A step's page holds its own columns, those its filters use, and one
  other step's on request; its rows are those of a row list.
- **A new step or column needs no page code.** The page is built from the columns a step declares
  (`Column`: type and description). Statistics that are specific to a step go into its
  `report_sections`, which the report job runs once and the step's page shows. Do not add
  step-specific code to the page, the engine or the server.
- **Every number is counted on all rows.** Nothing is sampled or estimated in the pages (a page with
  a sample inside it was built and replaced on 2026-12-15). The engine applies conditions with the
  pipeline's own `filtering.passes_condition`; do not write the filter rules a second time.
- **It opens with the step's configured filters set and every dataset selected**: what the page
  cannot show of a filter is said next to the list. Datasets (corpora) are tick boxes; counts,
  charts and rows are about the selected ones.
- **The conditions act on each other.** A column's chart shows the rows that the conditions on the
  other columns keep, every column has a small chart of that kind in its box, and all of them and
  the listed rows are redrawn on every change. A new control or view must follow this: it shows
  what the other conditions and the selected datasets leave, not the whole data.
- **Charts are interactive**: a bar under the pointer shows its range, its count, what the other
  conditions keep of it and a few rows of the data from it. They are drawn by the page's own code:
  no chart library, nothing loaded from outside.
- **A change answers fast.** What does not depend on the conditions is counted once per row list;
  a change only looks at the rows that are cut (0.02 to 0.11 s on 27.4 million rows). Keep it so:
  measure a new request on the full data before it goes into the page.
- **No help text in the page.** Tables, charts and rows, with headings and labels that say what
  they are. No paragraphs that teach how to read a quantile or a histogram (tried and removed on
  2026-12-15). One sentence says what a column is (its `Column.description`, so every column has
  one) and how many rows have a value.
- **Labels carry the meaning instead.** Quantiles are one table line whose headings name each
  point: smallest, 1 %, ..., median, ..., largest, mean. Never a heading like "quantile 0.9".
- **Every chart names both axes, with what is counted or measured.** Numbers are written out with
  thousands separators (4,000,000), never as an offset or in scientific notation. In a chart that
  is a picture (a step's section), every bar carries its number and a legend never covers a bar.
- **Outliers never squeeze a slider either.** A number's sliders run over the range its chart shows
  (whole numbers, or round steps), with "any" at each end; the number in view has wide sliders
  under its chart, lined up with its bars.
- **Outliers never squeeze a chart.** A number's chart covers the central 98 % of the rows the
  other conditions keep, and zooms when they keep a narrower range; a bar at each end holds the
  rest, says where it starts (`< 2.5`) and its count, and is cut at the height of the tallest bar.
  Every bar has the same width, and for whole numbers the same count of values, so no bar is
  taller only because of where its edges fall.
- **The row tables are standard tables.** A click on a heading sorts, a second turns the order
  round; a pager goes through all rows. Source and target share all the width that is left;
  value columns are narrow, with headings that wrap.
- **Confidentiality.** The pages show any row of the data. The server answers the machine it runs
  on only (unless `--host` is given), has no login, loads nothing from outside and prints no row.
  The work folder and its pulled copy (`dataset_preprocessing_output/`) stay out of version control
  and off W&B.
- **Tests.** `core/test_report_engine.py` checks the engine against hand-computed values on made-up
  rows and against the pipeline's filter; `core/test_report_server.py` asks the server over HTTP
  and runs the page's script with node against it, with stand-ins for the browser's elements
  (controls moved, datasets ticked, a column clicked, the pointer on a bar). A change to the
  engine, the server or the page goes through those tests.
- **Check it.** After changing a chart picture, render it and look at it: a test cannot see a
  cut-off label. The sandbox has no browser, so say so when the pages themselves were not looked at.

## A new environment on Slurm: check it before launching

The first time an environment is used on the cluster (a new `environment.yaml`, a reinstall, a
changed pin), give the developer the commands that check it **before** any launch command, without
being asked. A package's metadata does not show what breaks at import: on 2026-12-17 an install that
had stopped half way, a pyarrow that refuses numpy 1 and a package importing a module it does not
declare were each found only by these checks, after jobs had been submitted. In this order:

1. **Install, keeping the output**: `bash dataset_preprocessing/install.sh <name> 2>&1 | tee <name>_install.log`.
   It is complete when it ends with "Environment '<name>' installed in:".
2. **The import check, as a job runs it** (login node, seconds), for every environment in use:
   ```bash
   for name in comet_quality labse_similarity laser_similarity; do
       env=dataset_preprocessing/steps/$name/env
       echo "== $name"
       ls $env/installed_versions.txt
       PYTHONNOUSERSITE=1 $env/bin/python -c "import dataset_preprocessing.core.worker" && echo "core imports"
   done
   ```
3. **The control with the real model, on a GPU node**: each step's `test_step.py` in its own
   environment, in one `srun`, on made-up sentences, with the output kept so it can be pasted back:
   ```bash
   source dataset_preprocessing/local_setting.sh
   srun --partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G --time=01:00:00 bash -c '
   unset PYTHONPATH; export PYTHONNOUSERSITE=1
   for name in comet_quality labse_similarity laser_similarity; do
       echo "== $name"
       dataset_preprocessing/steps/$name/env/bin/python dataset_preprocessing/steps/$name/test_step.py \
           && echo "PASSED $name" || echo "FAILED $name"
   done' 2>&1 | tee environment_tests.log
   ```
4. **Say what a good run looks like**: `N passed` and `PASSED <name>`, the `control:` lines, and no
   `skipped:` line (a skip means the real model was not used, so the run shows nothing).
5. **Only then** the pilot (`LIMIT_SHARDS=1 ... launch.sh compute`), and after it the full launch.

List only the environments that are new or changed. For an environment outside
`dataset_preprocessing/` the same order holds: the import of the entry point with that
environment's Python, a small run on a GPU node with made-up input, then the launch. A fix found
this way goes into the `environment.yaml`, so the next install has it, and may be applied to the
installed environment with its own `pip` instead of a reinstall.

## Suspected bugs: quick tests before conclusions

A problem found by reading code, configs or model files is **suspected** until a run shows it. Before a
write-up, a plan change or a fix:

- **Say what the evidence shows and what it doesn't**, and which observation would confirm or refute it.
  Call it "suspected" or "untested" until then.
- **Write the smallest test that would show it** and give the developer the command to run it. This
  sandbox has no GPU or torch, so GPU tests run on the cluster.
  - A standalone script in the feature folder plus an sbatch wrapper that sources `install/path.sh` and
    waits for its GPU as `egs/job.sh` does.
    Call hfmt's own functions (`mt_model.load_base_model`, `inference_on_eval_data`) so the test runs the
    real code path, and include a control: a model or setting expected to behave.
  - Or a short throwaway training run: an existing experiment yaml with overrides (`checkpoint=`,
    `run_name=<topic>test_<model>`, `train.max_steps=50`, `train.eval_steps=25`, `wandb.enabled=false`).
    Check it composes (`DRYRUN=1`) and delete its run folder afterwards: it is not a result.
- **Inputs are made-up sentences, never dataset content**, and quick tests send nothing to W&B.
- **Read the output before concluding**: scores (TER far above 100 means run-on or chatty output),
  hypothesis lengths against the references, decode times, raw tokens.
- A cheap change that does nothing when the problem is absent may be proposed before a test, labelled
  as a safeguard, not a bug fix.

## Development workflow

Feature work lives under a `features/` directory. Each feature gets its own subdirectory
named `IDX_FEATURENAME`, where `IDX` is a zero-padded ordinal that orders features as they
are developed and `FEATURENAME` is a short, high-level descriptor (e.g. `03_shared_data_lib`).

Each feature directory contains three files:

- **`request.md`** — written entirely by the developer. A few sentences describing the
  feature to build. Claude does not generate this.
- **`plan.md`** — developed collaboratively. The developer asks Claude to draft a plan; Claude
  proposes an implementation approach and **actively surfaces risks and open questions**, then
  the two narrow it down to an actionable plan. Risk identification is the priority at this stage.
- **`todo.md`** — generated entirely by Claude when asked, from the finalized `plan.md`.
  Granular, checkbox-style steps covering every aspect of the plan — think of it as a set of
  well-scoped GitLab issues. Items are **semantically grouped and ordered to capture
  dependencies** between them. Check items off as they are completed.
  **Every group ends with a "Done when" block**: checkbox checks that show the group's work is
  correct, not only that it ran or that a file exists. Use tests against hand-computed values,
  controls expected to pass and to fail, counts compared with numbers measured beforehand, and a
  rerun that must give the same result. Where a check cannot be run in the sandbox (Slurm, GPU),
  say so and name the group that checks it on the cluster.

There is also a single high-level **`decisions.md`** (project root). Update it infrequently
and only to record important decisions and the context behind them — not routine progress.

## Commit messages

**Never run `git commit` yourself.** Claude must not execute `git commit` (or any
command that creates a commit) under any circumstances — not even when the developer
says "commit this" or "generate a commit". Instead, stage changes if helpful and
present the finished commit message for the developer to run themselves; the developer
always performs the actual commit. The same applies to `git push`.

Tie each commit to the feature and the `todo.md` phase it advances. Format the subject as
`<feature_dir>-<phase>: <summary>`, where `<feature_dir>` is the `features/` directory name
and `<phase>` is the todo group letter being worked on:

- **Subject line** — `<feature_dir>-<phase>: <clear, specific summary>`, e.g.
  `02_hydra_sweep-C: add committed sweep presets via +sweep= group`.
- **Body** — a very short, concise explanation of what else changed (one short paragraph or a
  couple of bullets). Keep it to the essentials; detail lives in `plan.md`/`todo.md`.

Example:

```
02_hydra_sweep-C: add committed sweep presets via +sweep= group

Add conf/sweep/ group with the first coarse mmtc fr-en preset (24-job grid).
Update the feature's todo.md/validation.md to mark group C done.
```

## Reminders

- Read relevant files before changing them; follow existing structure and patterns.
- Run tests after modifications; report failures honestly.
- Ask for clarification when feature requirements are unclear.
