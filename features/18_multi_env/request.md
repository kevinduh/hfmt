Replace the single default conda env (`hfmt`, in `~/.conda/envs`) with several version-pinned conda
environments that live inside this checkout. The purpose is to support having multiple version of transformers, VERL, etc. 

**Environments** (the version is in the name; an upgrade is a new environment)

- `hfmt-core-tfmr-5.8`: exactly today's versions (Transformers 5.8.0), should match current hfmt conda env.
- `hfmt-core-tfmr-5.18`: Transformers 5.18.0 with newer trl/peft, same torch 2.10. For new work. 5.18 is the
  version verl pins, so checkpoints pass easily between SFT and RL.
- `hfmt-verl0.10`: verl 0.10.0 with its own pins (Python 3.12, torch 2.14, vLLM 0.34, Transformers
  5.18.0). A100, L40S and H100/H200 only; no V100 support needed.
- `hfmt-verl-0.10-full` (added 2026-12-28): the same plus verl's optional packages, which must be compiled
  (flash-attn, and the Megatron ones such as NVIDIA apex and transformer-engine).
- The dataset preprocessing environments (feature 17) stay as they are: own folders, own `install.sh`,
  chosen by step.

**Layout and install**

- `install/envs/<name>/` holds the tracked definition and lock file; `env/<name>/` holds the installed
  environment (gitignored). One install script builds an environment by name.
- Remove the `transformers` submodule and the editable install; Transformers comes from pip.

**Choosing the environment**

- A new `env` key: default in `conf/config.yaml`, overridden in an experiment yaml or on the command line.
- `grid.py` checks that the environment is installed and saves its name in `run_config.yaml`; `job.sh`
  activates it. Resume and merge use the saved one; inference does too unless overridden.
- `env` can't be a sweep axis for now.
- The default becomes `hfmt-core-tfmr-5.18` once a short training run and an inference run give matching
  results in both core environments.

**Out of scope**

- verl training code (a later feature). Here `hfmt-verl-0.10` only has to install, import, and load a
  checkpoint saved by a core environment.
- Run folders from before this feature: they are only used with the old code.

See background: `claudechat.env-redesign.md` (design discussion, 2026-12-17). Where it differs, this file wins.
