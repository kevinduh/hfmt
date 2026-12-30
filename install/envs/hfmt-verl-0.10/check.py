"""Import check of hfmt-verl-0.10, run by install/install_env.sh from the repo root (no GPU needed): verl, vLLM, Ray
and hfmt's prompting and scoring code must import from this environment alone."""

import importlib
import sys

for name in ("torch", "torchvision", "torchaudio", "transformers", "peft", "accelerate", "datasets", "ray", "vllm",
             "tensordict", "transfer_queue", "hydra", "omegaconf", "sacrebleu", "sentencepiece", "wandb",
             "verl", "verl.trainer.main_ppo", "verl.trainer.ppo.v1", "verl.workers.rollout.vllm_rollout",
             "vllm.entrypoints.llm",   # lazily loaded: importing the package isn't enough
             "hfmt.mt_model", "hfmt.hydra_config"):
    importlib.import_module(name)

import torch
import transformers
from hfmt.mt_model import score

for module in (torch, transformers, sys.modules["vllm"], sys.modules["verl"]):
    assert module.__file__.startswith(sys.prefix), f"{module.__name__} is loaded from {module.__file__}"
assert torch.__version__.split("+")[0] == "2.14.0", f"torch is {torch.__version__}, expected 2.14.0"
assert torch.version.cuda.startswith("13."), f"torch is built for CUDA {torch.version.cuda}, expected 13"
score(["The cat sleeps on the chair ."], ["The cat sleeps on the chair ."])
print("check.py: all imports work")
