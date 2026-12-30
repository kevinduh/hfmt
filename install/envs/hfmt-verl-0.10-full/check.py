"""Check of hfmt-verl-0.10-full, run by install/install_env.sh from the repo root: the imports of hfmt-verl-0.10's check,
then those of flash attention and of verl's Megatron backend. With a GPU it also calls each compiled package once:

    HFMT_ENV=hfmt-verl-0.10-full source install/path.sh; PYTHONPATH=$PWD python install/envs/hfmt-verl-0.10-full/check.py
"""

import importlib
import importlib.metadata
import runpy
import sys
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "hfmt-verl-0.10" / "check.py"))     # also: torch is still 2.14.0

for name in ("flash_attn", "flash_attn_2_cuda", "apex", "apex.normalization", "amp_C", "transformer_engine",
             "transformer_engine.pytorch", "megatron.core", "megatron.bridge", "verl.workers.engine.megatron.transformer_impl"):
    module = importlib.import_module(name)
    assert module.__file__.startswith(sys.prefix), f"{name} is loaded from {module.__file__}"
# The `apex` on PyPI is an unrelated package without these; amp_C above is a compiled part of NVIDIA's.
from apex.normalization import FusedLayerNorm
from apex.optimizers import FusedAdam
for name, version in (("flash_attn", "2.8.3"), ("transformer_engine_torch", "2.20.2"), ("megatron-bridge", "0.6.2")):
    assert importlib.metadata.version(name) == version, f"{name} is {importlib.metadata.version(name)}, expected {version}"

import torch
if torch.cuda.is_available():
    import transformer_engine.pytorch as te
    from flash_attn import flash_attn_func
    q = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16)          # batch, length, heads, size per head
    ours = flash_attn_func(q, q, q, causal=True)
    p = q.float().transpose(1, 2)
    expected = torch.nn.functional.scaled_dot_product_attention(p, p, p, is_causal=True).transpose(1, 2)
    assert (ours.float() - expected).abs().max() < 0.05, "flash_attn differs from torch's attention"
    x = torch.randn(4, 64, device="cuda", requires_grad=True)
    norm = FusedLayerNorm(64).cuda()
    assert torch.allclose(norm(x), torch.nn.functional.layer_norm(x, (64,)), atol=1e-5), "apex FusedLayerNorm is wrong"
    linear = te.Linear(64, 64, device="cuda")
    y = linear(norm(x))
    # It multiplies float32 in TF32, whose error here is 2e-4 (torch's own TF32: the same).
    assert torch.allclose(y, norm(x) @ linear.weight.T + linear.bias, atol=2e-3), "transformer-engine Linear is wrong"
    optimizer = FusedAdam(list(linear.parameters()) + list(norm.parameters()))
    before = linear.weight.detach().clone()
    y.square().sum().backward()
    optimizer.step()
    assert not torch.equal(before, linear.weight), "apex FusedAdam changed nothing"
    print(f"check.py: flash-attn, apex and transformer-engine work on {torch.cuda.get_device_name()}")
print("check.py: all imports of the full environment work")
