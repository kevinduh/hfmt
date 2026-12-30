#!/bin/bash
# Compiles what hfmt-verl-0.10-full has beyond its lock; run by install/install_env.sh after the lock is installed.
#
#   bash build.sh <the environment's python>                              # build all and install
#   WHEELS=<folder> bash build.sh <python> <flash_attn|apex|transformer_engine>   # build one wheel into the folder, only
#
# Needs the CUDA compiler but no GPU: run the install on a CPU node with many cores (install/envs/<name>/requirements.in).
# --no-build-isolation: compile against the environment's own torch. --no-deps: a build can't replace torch.
set -euo pipefail
python=$(realpath -s "$1"); only=${2:-}
source /etc/profile.d/modules.sh 2>/dev/null || source /etc/profile.d/lmod.sh 2>/dev/null || true
module unload cuda/toolkit nccl cudnn 2>/dev/null || true
module load cuda/toolkit/13.1.2-1      # for compiling only; at run time the wheels' own CUDA 13.0 libraries are used
PATH=$(dirname "$python"):$PATH; export PATH      # ninja
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
export TORCH_CUDA_ARCH_LIST="8.0;8.9;9.0" FLASH_ATTN_CUDA_ARCHS="80;90"      # A100, L40S, H100/H200; not the V100
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export WHEELS=${WHEELS:-$work/wheels}; mkdir -p "$WHEELS"

fetch() {   # fetch <url> <sha256>: unpack a source archive in $work and enter its folder
    curl --fail --silent --show-error --location --output "$work/$2.tar.gz" "$1"
    echo "$2  $work/$2.tar.gz" | sha256sum --check --quiet
    mkdir "$work/$2"; tar xzf "$work/$2.tar.gz" -C "$work/$2" --strip-components=1; cd "$work/$2"
}
wheel() { "$python" -m pip wheel . --verbose --no-build-isolation --no-deps --wheel-dir "$WHEELS" "$@"; }

build_flash_attn() (   # torch 2.14's headers need C++20, flash-attn asks for 17
    fetch https://files.pythonhosted.org/packages/source/f/flash_attn/flash_attn-2.8.3.tar.gz 1e71dd64a9e0280e0447b8a0c2541bad4bf6ac65bdeaa2f90e51a9e57de0370d
    sed -i 's/-std=c++17/-std=c++20/' setup.py
    FLASH_ATTENTION_FORCE_BUILD=TRUE NVCC_THREADS=2 wheel
)
build_apex() (         # NVIDIA's, tag 26.09. The `apex` on PyPI is an unrelated package.
    fetch https://github.com/NVIDIA/apex/archive/8a6508aaad6e75a2b939e33f308cd63d745d97f1.tar.gz 59b3e915823a2f41fec7f8cb20b4a558c9658839709f171953c1f6c16a8975f8
    # It refuses CUDA 13.1 for a torch built with 13.0; NVIDIA keeps minor versions compatible.
    sed -i 's/if bare_metal_version != torch_binary_version:/if bare_metal_version.major != torch_binary_version.major:/' setup.py
    wheel --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext"
)
build_transformer_engine() (   # only its torch part; the core (transformer-engine-cu13) is a wheel in the lock
    # NVIDIA_WHEELS: headers of the environment's CUDA packages; the cluster toolkit has no NCCL.
    fetch https://files.pythonhosted.org/packages/source/t/transformer_engine_torch/transformer_engine_torch-2.20.2.tar.gz 4c40ced8a6261649e689076f198d4feaf02277b1ba18931a66eccdaceb33c43e
    NVTE_BUILD_USE_NVIDIA_WHEELS=1 NVTE_PYTORCH_FORCE_BUILD=TRUE NVTE_NO_LOCAL_VERSION=1 wheel
)
if [ -n "$only" ]; then "build_$only"; exit; fi

echo "Compiling flash-attn, apex and transformer-engine side by side; 20 to 40 minutes on 40 cores"
declare -A pid
for name in flash_attn apex transformer_engine; do "build_$name" > "$work/$name.log" 2>&1 & pid[$name]=$!; done
for name in "${!pid[@]}"; do
    if wait "${pid[$name]}"; then echo "built $name"; else tail -n 60 "$work/$name.log"; echo "$name failed" >&2; exit 1; fi
done
"$python" -m pip install --no-deps --no-index "$WHEELS"/*.whl

# megatron-bridge asks for transformers<=5.12.1, wandb==0.29.0 and packages it doesn't need here. verl uses it with
# transformers 5.18 and drops its requirements (pyproject.toml, dependency-metadata); do the same, so that `pip check`
# still checks everything else.
"$python" -m pip install --no-deps megatron-bridge==0.6.2
metadata=$("$python" -c 'import importlib.metadata as m; print(m.distribution("megatron-bridge")._path / "METADATA")')
sed -i '/^Requires-Dist:/d' "$metadata"
