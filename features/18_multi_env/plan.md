# 18_multi_env: plan (v2, final)

Status: **final** (2026-12-28). Q1-Q5 are decided (last section). Next: `todo.md`.

## Request (summary)

- Replace the conda env `hfmt` with version-pinned envs inside this checkout: `hfmt-core-tfmr-5.8`,
  `hfmt-core-tfmr-5.18`, `hfmt-verl-0.10`, and (added 2026-12-28, Q4) `hfmt-verl-0.10-full`.
- Definitions and lock files in `install/envs/<name>/`; installed envs in `env/<name>/` (gitignored).
- Remove the `transformers` submodule and the editable install.
- New `env` key: default in `conf/config.yaml`, overridable, saved in `run_config.yaml`, activated by `job.sh`.
- Out of scope: verl training code, old run folders, the preprocessing envs (feature 17).

## Starting point (checked 2026-12-28)

**Current env**
- Python 3.13, Transformers 5.8.0, torch 2.10.0+cu128, trl 1.3.0, peft 0.19.1, accelerate 1.13.0,
  bitsandbytes 0.49.2, datasets 4.8.5, hydra-core 1.3.7. Transformers is an editable install, from the
  `wmt25/hfmt` clone (claudechat file, §1).
- The install scripts pin only Transformers, torch and Hydra. trl, peft, etc. are whatever is newest on the day,
  so running them now would not give today's env.

**Where the env is chosen**
- `install/path.sh` has `conda activate hfmt` and loads the CUDA 12.8 and NCCL modules. It is sourced by
  `egs/launch.sh`, `egs/job.sh`, three recipes in `egs/translation/` and `egs/summarization/`, and
  `features/16_cpt/test_packing_leak.sh`.
- `launch.sh` activates it *before* `grid.py` runs, so before the config is known. `grid.py` needs only Hydra.
- `tools/run_status.py` prints `sbatch ... egs/job.sh <kind> <folder>` commands that don't go through `launch.sh`.

**Versions** (`uv pip compile`, Linux x86_64; resolved only, nothing installed or run)

| | core-tfmr-5.8 | core-tfmr-5.18 | verl-0.10 |
|---|---|---|---|
| Python | 3.13 | 3.13 | 3.12 (verl needs < 3.13) |
| torch | 2.10.0+cu128 | 2.10.0+cu128 | 2.14.0 (CUDA 13 packages) |
| Transformers | 5.8.0 | 5.18.0 | 5.18.0 |
| trl | 1.3.0 | 1.20.0 | not included |
| peft | 0.19.1 | 0.22.0 | 0.22.0 |
| accelerate | 1.13.0 | 1.16.0 | 1.16.0 |
| bitsandbytes | 0.49.2 | 0.51.0 | not included |
| datasets | 4.8.5 | 5.2.0 | set by the lock |
| other | | | vLLM 0.34.0, Ray 2.61.0 |

- The verl column is `verl` + `vllm`, without verl's `[vllm]` extra; that is `hfmt-verl-0.10`.
- **`pip install verl[vllm]` can't work as published.** The extra needs `deep-ep==1.2.1`, which is not on PyPI, and
  `apex`, which on PyPI is an **unrelated project** (a Pyramid web toolkit), not NVIDIA's apex. So
  `hfmt-verl-0.10-full` needs its own recipe (§6), and `apex` must never be installed by name.
- GPU driver 580 on the one V100 and one L40S node checked, which is recent enough for CUDA 13.

**What changes between trl 1.3.0 and 1.20.0** (read from the two packages)
- Every `SFTConfig` field in 1.3.0 is still there. The per-example `chat_template_kwargs` column is still used for both renders.
- **The prompt-mismatch warning was reworded**: "Mismatch between tokenized prompt" is now "The tokenized prompt is
  not a prefix of ...". `run_status.py` `BAD_WARNINGS` looks for the old text, so on 5.18 it would silently miss
  the problem. The masking in that case changed too: the completion now starts where the two diverge.
- Transformers' "There were missing keys in the checkpoint model loaded" is unchanged in 5.18.0.
- Transformers' Qwen3.5 modeling code differs between 5.8.0 and 5.18.0. Effect on scores unknown.

**verl 0.10.0 and W&B** (read from the package)
- The default logger is `["console", "wandb"]`: W&B is **on** unless changed.
- `trainer.log_val_generations` (default 0) uploads validation inputs and outputs as a W&B table when above 0.
- `wandb.init` is called without `console="off"`.

**verl 0.10.0 and its optional packages** (read from the package)
- Its Hugging Face model config defaults to `attn_implementation="flash_attention_2"`, which needs flash-attn. Without
  it, `override_config.attn_implementation=sdpa` must be set.
- apex, transformer-engine and megatron-bridge are for its Megatron backend; deep-ep is for mixture-of-experts models.
- flash-attn and `transformer-engine-torch` come as source only and must be compiled against torch 2.14. The cluster
  has gcc 11.5 and a `cuda/toolkit/13.1.2-1` module; the wheels use CUDA 13.0.

## Design

### 1. Files

```
install/
├── install_env.sh <name>      # builds env/<name>/
├── path.sh                    # activates $HFMT_ENV
├── conda.sh                   # the cluster's conda (one place for its path)
├── compare_with_lock.py       # installed versions against a lock
└── envs/<name>/
    ├── python_version         # e.g. 3.13
    ├── requirements.in        # what we ask for, with reasons in comments
    ├── requirements.lock      # every package, exact version
    ├── check.py               # imports that must work (no GPU)
    ├── modules.sh             # cluster modules for this env (may load none)
    └── build.sh               # only verl-full: packages that must be compiled
env/<name>/                    # the conda env (gitignored: /env/)
```

- Removed: `install_hf_default.sh`, `install_hf_custom.sh`, `check_versions.py`, `.gitmodules`, `transformers/`.
- **Lock files.** For `core-tfmr-5.8` the lock comes from the existing env's `pip freeze`, not a new resolution (a new
  one picks e.g. another numpy and huggingface-hub). Only the editable Transformers line changes, to `transformers==5.8.0`.
  Conda-installed packages and the unused `hydra-submitit-launcher` and `hydra-colorlog` are cleaned up by hand. The other
  two are made with `uv pip compile`.
- **An env never changes.** An upgrade is a new name and folder.

### 2. `install_env.sh <name>`

Same behaviour as `dataset_preprocessing/install.sh`: refuses an unknown name or an existing folder, unsets
`PYTHONPATH`, sets `PYTHONNOUSERSITE=1`. Steps:

1. `conda create --prefix env/<name> python=<python_version>`.
2. `pip install --no-deps -r requirements.lock` (with the PyTorch cu128 index for the core envs).
3. `pip check`, then `check.py`.
4. Run the env's `build.sh` if it has one, then the checks of step 3 again. Write `installed_versions.txt` and compare it with the lock.
5. Write the marker `env/<name>/.complete`. A half-finished install has no marker and is refused at launch.

### 3. `path.sh`

- Activates `env/$HFMT_ENV` and sources that env's `modules.sh`. Fails with a clear message if `HFMT_ENV` is unset or
  the env has no `.complete`. There is no default here.
- Uses a variable, not an argument: a script sourced without arguments sees its caller's `$1`.
- Sets `PYTHONNOUSERSITE=1`. `launch.sh` and `job.sh` set `PYTHONPATH` to the repo only, dropping the caller's.
- Unloads the CUDA, NCCL and cuDNN modules before loading the env's own: `sbatch` passes the login shell's
  `LD_LIBRARY_PATH` on to the job, so core's modules would otherwise reach a verl job.

### 4. Choosing the env

- `hydra_config.py`: `env: str = MISSING`. `conf/config.yaml`: `env: hfmt-core-tfmr-5.8`, changed to `5.18` in phase E.
- `grid.py`, in `_compose_checked`: `env/<cfg.env>/.complete` must exist, else exit with the install command. A sweep
  over `env` is refused. Resume and merge already accept only `slurm.*`, so they keep the saved env; `inf` accepts `env=...`.
- **`job.sh` reads the env from the saved config in its own folder** (`run_config.yaml`, or `inf_config.yaml` for `inf`):
  the top-level `env:` line, read with `sed` because no Python is active yet.
  - This replaces what I said in our discussion (`launch.sh` passing the name). One source of truth, and
    `run_status.py`'s printed `sbatch egs/job.sh` commands and requeued jobs work unchanged.
- `launch.sh` runs `grid.py` in one fixed env, set by a line in `launch.sh`. It sets `HFMT_ENV` itself, so a value left
  in your shell has no effect.
- The recipes and `test_packing_leak.sh` set `HFMT_ENV` themselves.
- By hand: `HFMT_ENV=hfmt-core-tfmr-5.8 source install/path.sh`.

### 5. Code changes for the newer versions

- `BAD_WARNINGS`: add the new trl wording next to the old one, with a test for each.
- Anything else phase D finds. If a version difference needs a branch in code, it goes into one `hfmt/compat.py`,
  created only if needed.

### 6. verl envs

| | `hfmt-verl-0.10` | `hfmt-verl-0.10-full` |
|---|---|---|
| For | RL with the FSDP backend, `sdpa` attention | flash attention, Megatron backend |
| Contents | verl, vLLM, peft, sacrebleu, hydra-core 1.3.7 | the same lock, plus the packages below |
| Install | wheels only | compiles on a GPU node |

- Both include what hfmt's prompting and scoring code imports. `modules.sh` loads nothing at run time: the wheels
  bring their own CUDA 13 libraries.
- **`full` is added in two stages, each checked before the next:**
  1. flash-attn 2.8.3. The most useful one: it is verl's default attention.
  2. The Megatron packages: transformer-engine 2.20.2 with its torch part, megatron-core, megatron-bridge 0.6.2, and
     NVIDIA apex from its GitHub repository at a fixed commit.
- deep-ep is left out: none of our models are mixture-of-experts.
- If stage 2 can't be built, `full` ships with stage 1 only and that is written down.
- Compiled packages go in `install/envs/hfmt-verl-0.10-full/build.sh`, run by `install_env.sh` after the lock is
  installed. It loads the CUDA 13 toolkit for the build only, and uses `--no-build-isolation --no-deps` so a build
  can't replace torch.
- **Both pass when**, on an A100 or L40S: torch sees the GPU, `import verl` works, and Transformers and vLLM each load a
  merged checkpoint saved by `core-tfmr-5.18` and generate from made-up sentences. `full` also does this with
  `flash_attention_2`, and imports each stage 2 package.
- No verl training and no W&B in this feature. The W&B findings above go into `CLAUDE.md` now, as rules for the later
  RL feature: no `log_val_generations`, console capture off.

## Risks

| # | Risk | How we handle it |
|---|---|---|
| R1 | 5.18 gives different scores (Qwen3.5 code changed, trl masking changed) | Phase D compares before the default changes |
| R2 | The new `core-tfmr-5.8` isn't really today's env | Lock from `pip freeze`; predictions compared with the old env |
| R3 | trl's reworded warning goes unnoticed | `BAD_WARNINGS` gets both wordings |
| R4 | CUDA 12.8 modules break verl's CUDA 13 libraries (as an old cuDNN module did in feature 15) | Modules per env, unloaded first; tested from a shell with core active |
| R5 | verl or vLLM resolves but doesn't install or run here | Built separately, after core works; core doesn't depend on it |
| R5b | `full` doesn't compile, or a build pulls in another torch | Own env, in two stages; `--no-deps`; torch version checked after each build |
| R5c | The wrong `apex` gets installed from PyPI | Installed only by GitHub URL and commit; `check.py` checks it is NVIDIA's |
| R6 | A checkpoint saved by one env doesn't load in another | Round-trip test both ways between the core envs, and 5.18 to verl |
| R7 | Someone runs `pip install` inside an env | `job.sh` logs the main versions at job start (local log only) |
| R8 | Envs are large and `/expscratch/kduh` is 89% full (1.4 TB free) | Measure the first one before building the others |
| R9 | Moving or renaming the checkout breaks the envs | Documented; reinstall from the lock |

**Do not delete yet:** the conda env `hfmt` and the `wmt25/hfmt` clone it depends on. The old code needs both.

## Phases

- **A. Definitions and installer.** Locks, `install_env.sh`, `.gitignore`. Build `core-tfmr-5.8`, measure its size.
- **B. Selection.** `env` key, `grid.py` checks, `job.sh`, `launch.sh`, `path.sh`, recipes, tests in `test_grid.py`.
- **C. Check `core-tfmr-5.8` against the old env.** Then remove the submodule and the old install scripts.
- **D. `core-tfmr-5.18`.** Build, `BAD_WARNINGS`, compare with 5.8 (below).
- **E. Change the default** to `core-tfmr-5.18`, if D passes and you agree.
- **F. `hfmt-verl-0.10`.** Build and run the checks in §6.
- **G. `hfmt-verl-0.10-full`.** Stage 1, then stage 2.
- **H. Docs.** README install section, `CLAUDE.md` (structure, env rules, verl W&B rule), `decisions.md`.

F needs only A and D's env, so it can run alongside E. G needs F. H doesn't wait for G: a failed build must not hold up the rest.

## Verification

Following `CLAUDE.md`, "A new environment on Slurm": install with the output kept, import check, a small GPU run on
made-up input, then real runs. You run the GPU steps; I give the commands. Runs that use the dataset set
`wandb.enabled=false`, and I compare scores, not text.

**C: `core-tfmr-5.8` against the old `hfmt` env.** Same code, same GPU type.
- Zero-shot `inf` with Qwen3.5: `test<i>.pred.trg` byte-identical. First run the old env twice; if it doesn't match
  itself, the allowed difference is what those two runs show.
- A 50-step LoRA run: the same losses, to the same standard.

**D: `core-tfmr-5.18` against `core-tfmr-5.8`.** Identical output isn't expected.
- Prompts and token ids of made-up sentences: identical for Qwen3.5, Gemma 3 and Tiny Aya.
- Zero-shot `inf` for those three models: BLEU within 0.5. One more `inf` pair on a V100, same limit.
- One short LoRA training per model, two seeds in each env: the difference between the envs' mean dev BLEU is no
  larger than the difference between seeds, and `model_dev_check` is ok.
- One short full fine-tune of Qwen3.5: `model_dev_check` ok (checkpoint reloading has failed for this model before).
- One short qlora run, then merge, then `inf` (bitsandbytes and peft both change).
- One short CPT run (`packing_strategy=wrapped`): finishes, `model_dev_check` ok.
- A resumed run: continues from the right step.
- An adapter and a merged model saved in each env load in the other.

**Without a GPU:** `test_grid.py` and `test_run_status.py` in both core envs, with new tests for: unknown env refused,
half-installed env refused, `env` sweep refused, saved `env:` line readable by `job.sh`'s `sed`, `env` kept on resume,
and a stale `HFMT_ENV` ignored.

## Decisions (developer, 2026-12-28)

- **Q1. V100:** one V100 `inf` comparison is part of phase D.
- **Q2. What counts as a match in D:** the limits above (0.5 BLEU zero-shot, seed difference for training). If a model
  fails, 5.8 stays the default until we know why.
- **Q3. Pair:** mmtc fr-en.
- **Q4. verl's extra packages:** wanted, so there are two verl envs (§6).
- **Q5. Notebooks:** not used. `ipykernel` and `ipywidgets` are left out of every env, 5.8 included; nothing in the repo
  imports them.
