"""Import check of hfmt-core-tfmr-5.18, run by install/install_env.sh from the repo root (no GPU needed):
every package the code uses, then hfmt's own modules, must import from this environment alone."""

import importlib
import sys

for name in ("torch", "torchvision", "torchaudio", "transformers", "trl", "peft", "accelerate", "bitsandbytes",
             "datasets", "sentencepiece", "hydra", "omegaconf", "sacrebleu", "evaluate", "wandb", "rouge_score",
             "nltk", "sacremoses", "yaml",
             "trl.trainer.sft_trainer", "transformers.trainer",   # lazily loaded: importing the package isn't enough
             "hfmt.grid", "hfmt.mt_model", "hfmt.train_common", "hfmt.sft_translation",
             "hfmt.cpt_monotext_bitext", "hfmt.inf_translation", "hfmt.merge_model"):
    importlib.import_module(name)

import torch
import transformers
# An editable install would load another clone's code while reporting the locked version.
assert transformers.__file__.startswith(sys.prefix), f"transformers is loaded from {transformers.__file__}"
assert torch.version.cuda == "12.8", f"torch is built for CUDA {torch.version.cuda}, expected 12.8"
print("check.py: all imports work")
