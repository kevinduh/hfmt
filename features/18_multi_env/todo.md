# 18_multi_env: todo

Generated from `plan.md` (v2, final). Order: A and B first; C needs both; D needs C; E needs D; F needs A and D's env;
G needs F; H doesn't wait for G. Commit once per group, subject `18_multi_env-<group>: <summary>`; Claude presents the
message and the developer commits.

Ground rules for every group:
- **[cluster]** marks steps the developer runs; Claude gives the commands and says what a good run looks like.
- **No dataset content to W&B.** Every run here sets `wandb.enabled=false`; checks use made-up sentences or scores only.
- **Throwaway runs** are named `run_name=p18<group>test_<topic>` and deleted once confirmed.
- **Never delete** the conda env `hfmt` or the `wmt25/hfmt` clone: the old code needs both.
- **An env is not repaired by hand.** Fix its definition, remove `env/<name>/`, install again.
- Stage files by name.

## A. Definitions and installer (plan §1, §2)

- [x] `.gitignore`: add `/env/` (leading slash: only the repo root).
- [x] `install/envs/hfmt-core-tfmr-5.8/`: `python_version`, `requirements.in`, `modules.sh` (today's CUDA 12.8 and NCCL
      modules, with the cuDNN comment moved from `path.sh`), `check.py`.
- [x] Its `requirements.lock` from the old env's `pip freeze`: Transformers line -> `transformers==5.8.0`; drop
      `hydra-submitit-launcher`, `hydra-colorlog`, the Jupyter packages and what only they need; no `file://` lines.
- [x] `install/install_env.sh <name>`: the steps of plan §2, including the optional `build.sh` and the `.complete` marker.
- [x] [cluster] Install `hfmt-core-tfmr-5.8`, output kept. Record its size in `data.md` (R8).

### Done when
Checked 2026-12-28 with tiny environments in a scratch copy of `install/`. Also: the lock equals the old env's versions
(105 packages), and `check.py` run in the old env stops only at its editable Transformers.
- [x] No argument, an unknown name and an existing folder are each refused, with nothing written.
- [x] An install broken on purpose (a nonexistent version in a scratch copy) exits non-zero and leaves no `.complete`.
- [x] `installed_versions.txt` equals the lock, and `pip check` is clean.
- [x] Transformers is loaded from `env/hfmt-core-tfmr-5.8/`, not from another clone (`transformers.__file__`).

## B. Choosing the env (plan §3, §4)

- [x] `hydra_config.py`: `env: str = MISSING`. `conf/config.yaml`: `env: hfmt-core-tfmr-5.8`, with a one-line comment.
- [x] `grid.py`: check that the env has `.complete` (else exit with the install command); refuse an `env` sweep. The env
      folder is a module constant, so tests can point it at a made-up one.
- [x] `path.sh`: activate `env/$HFMT_ENV`; no default; `PYTHONNOUSERSITE=1`; unload CUDA/NCCL/cuDNN, then source `modules.sh`.
- [x] `job.sh`: read `env:` from the folder's saved config (`inf_config.yaml` for `inf`, else `run_config.yaml`) and exit
      with a clear message if there is none. `PYTHONPATH` = repo only. Log the main package versions at job start (R7).
- [x] `launch.sh`: set `HFMT_ENV` to its fixed env for `grid.py`; `PYTHONPATH` = repo only.
- [x] Set `HFMT_ENV` in the three recipes and `features/16_cpt/test_packing_leak.sh`; update the header of `tools/inspect_model.py`.
- [x] `test_grid.py`: existing tests use a made-up env folder. `test_configs_saved_before_cpt_still_compose`
      still passes unchanged; a new test expects a config without `env` to fail.
- [x] New tests: unknown env, env without `.complete`, `env` sweep refused; `env` saved, kept on resume and merge,
      overridable for `inf`; the `env:` line of a saved config read back by `job.sh`'s own command.

### Done when
Checked 2026-12-28; the GPU runs are in `data.md`. The recipes and `test_packing_leak.sh` were not run.
- [x] `test_grid.py` and `tools/test_run_status.py` pass in the new env.
- [x] `DRYRUN=1` works for `sft`, `cpt`, `inf` and `merge`, also with `HFMT_ENV=wrong` exported in the shell.
- [x] `path.sh` with `HFMT_ENV` unset fails with its message instead of using some env.
- [x] [cluster] A 5-step run starts, and its log shows the env's versions.

## C. `core-tfmr-5.8` against the old env (plan "Verification")

- [x] [cluster] Old env, in a separate clone at the commit before this feature: zero-shot `inf` with Qwen3.5 on mmtc fr-en,
      **twice**, and a 50-step LoRA run. Same GPU type for everything in this group.
- [x] [cluster] The same `inf` and LoRA run in `hfmt-core-tfmr-5.8`.
- [x] Compare prediction files (count of differing lines only) and the loss per step; results in `data.md`.
- [x] Remove the submodule (`git rm transformers`, `.gitmodules`), `install_hf_default.sh`, `install_hf_custom.sh` and
      `check_versions.py`.

### Done when
Checked 2026-12-29; numbers in `data.md`. The fresh clone was an export of the staged tree, in which `test_grid.py` and
`test_run_status.py` pass.
- [x] New against old differs no more than old against old.
- [x] A fresh clone has no submodule, and nothing outside `features/`, `decisions*.md` and the claudechat file mentions
      `install_hf` or the submodule.

## D. `hfmt-core-tfmr-5.18` (plan §5, "Verification")

- [x] Definition and lock (`uv pip compile`; pins as in the plan's table; no Jupyter packages).
- [x] [cluster] Install, import check. (No separate GPU check on made-up sentences: the first GPU job was the V100 `inf`.)
- [x] `run_status.py` `BAD_WARNINGS`: add "The tokenized prompt is not a prefix of" next to the old text; one test per wording.
- [x] Script in this folder: prompts and token ids of made-up sentences for Qwen3.5, Gemma 3 and Tiny Aya; run in both envs, diff.
- [x] [cluster] Zero-shot `inf`, three models, both envs. One more pair on a V100.
- [x] [cluster] Short LoRA training, three models, two seeds, both envs.
- [x] [cluster] In 5.18: short full fine-tune of Qwen3.5; short qlora run, merged and decoded; short CPT run
      (`packing_strategy=wrapped`); one run cancelled and resumed.
- [x] [cluster] An adapter and a merged model from each env decoded in the other.
- [x] Table of all scores in `data.md` (scores only).
- [x] Added: `WANDB_ERROR_REPORTING=false` in the three training scripts (the wandb package sends its own error reports,
      with exception text, in both envs).

### Done when
Checked 2026-12-29; numbers in `data.md`.
- [x] Token ids are identical for all three models.
- [x] Zero-shot BLEU differs by at most 0.5 for each model, V100 pair included.
- [x] Training: the difference between the envs' mean dev BLEU is no larger than the difference between seeds.
- [x] `model_dev_check` is ok in every training run, and `run_status.py` reports no known-bad warning.
- [x] The resumed run continues from the right step.
- [x] Any limit missed is explained in `data.md` and decided by the developer before E. (None missed.)

## E. Change the default

- [x] Developer agrees, based on `data.md`.
- [x] `conf/config.yaml` and `launch.sh`'s fixed env -> `hfmt-core-tfmr-5.18`.

### Done when
- [x] A launch without `env=` saves 5.18; `env=hfmt-core-tfmr-5.8` still works; a run started before the change still
      resumes in 5.8.

Checked with a 50-step LoRA run on a V100, started with 5.8 as the default, cancelled after step 25 and resumed after the
change: it finished in 5.8 (PEFT 0.19.1), steps 1 to 50 once each. The two launches were dry runs. The shell recipes in
`egs/translation/` and `egs/summarization/` stay on 5.8: not tested in 5.18.

## F. `hfmt-verl-0.10` (plan §6)

- [x] Definition and lock (`verl==0.10.0`, `vllm==0.34.0`, `transformers==5.18.0`, Python 3.12; the
      `[verl-core]` extra, which verl's trainer needs, not `[vllm]`).
- [x] [cluster] Install, output kept; import check of verl, vLLM, Ray and hfmt's prompting and scoring code.
- [x] Script + sbatch wrapper in this folder: load a merged checkpoint with Transformers (`sdpa`) and with vLLM, generate from
      made-up sentences. Control: the same checkpoint and sentences in `core-tfmr-5.18`.
- [x] [cluster] Run it on an A100 or L40S, submitted from a shell that has the core modules loaded (R4).

### Done when
- [x] Both generate; the Transformers output is close to the control, and any difference is noted.
- [x] The job uses the env's CUDA 13 libraries, not the 12.8 module's (`LD_LIBRARY_PATH` logged).

Beyond the plan: `modules.sh` turns off vLLM's and Ray's usage reports, W&B's console capture and its error reports.

## G. `hfmt-verl-0.10-full` (plan §6)

- [x] Definition: F's lock, plus `build.sh`.
- [x] Stage 1: flash-attn 2.8.3 compiled with the CUDA 13 toolkit module, on a CPU node (no GPU needed). [cluster]
- [x] Run F's script with `flash_attention_2`. [cluster]
- [x] Stage 2: pick versions of megatron-core and the NVIDIA apex commit that fit torch 2.14; add them, transformer-engine
      and megatron-bridge. [cluster]
- [x] `check.py`: imports each package, checks `apex` is NVIDIA's, and torch is still 2.14.0.

### Done when
- [x] Stage 1: output close to F's `sdpa` output on the same sentences.
- [x] Stage 2: `check.py` passes on a GPU node; or the failure and the decision to stop at stage 1 are in `data.md`.
- [x] A reinstall from the definition alone gives the same versions.

Reinstall: the trial wheels were built first, then the env was installed from the definition alone, compiling again: same versions.

## H. Docs

Installation, the `env` key and the env rules for the core env were written with group C; what is left is the envs
added since (which env for what, sizes), verl, and `decisions.md`.

- [x] README: installation (which env for what, `install_env.sh`, disk size from `data.md`), the `env` key, using an env by hand.
- [x] `CLAUDE.md`: project structure, configuration and commands sections; env rules (never change an env, a checkout can't
      be moved); verl W&B rule (`log_val_generations` 0, `trainer.logger` set explicitly, console capture off).
- [x] `decisions.md`: why several pinned envs in the checkout, pip instead of the submodule, `job.sh` reading the saved env.
- [x] `claudechat.env-redesign.md`: deleted (developer, 2026-12-29).

### Done when
- [x] A fresh clone set up by following only the README runs `test_grid.py`. [cluster]
- [x] No doc still describes the `hfmt` env as the default or the submodule.

Fresh clone: a local clone of the branch with these docs applied, on a CPU node: the README's install line, then `test_grid.py`
(43 passed) and `test_run_status.py` (26 passed).
