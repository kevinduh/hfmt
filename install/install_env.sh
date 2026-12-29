#!/bin/bash
# Install one of the repo's conda environments (feature 18_multi_env).
#
#   bash install/install_env.sh <name>          # e.g. hfmt-core-tfmr-5.18
#
# <name> is a folder of install/envs/, which defines the environment:
#   python_version      the Python to install
#   requirements.in     the packages we asked for (for the reader; not used here)
#   requirements.lock   every package with its exact version: what is installed
#   build.sh            optional: packages that must be compiled, installed after the lock
#   check.py            imports that must work
#   modules.sh          cluster modules, loaded when the environment is activated (not here)
# It is installed in env/<name>/ (git-ignored). The file env/<name>/.complete is written last, so an
# environment without it is a failed install. An installed environment is never changed: to reinstall,
# remove its folder; for other versions, add a new definition under a new name.
#
# The install sees only the new environment: pip counts a package in ~/.local or on PYTHONPATH as
# installed and leaves it out of the environment, where a job then cannot import it.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 1. Refuse an unknown name or an existing folder before writing anything.
usage() {
    echo "usage: bash install/install_env.sh <name>, one of:" >&2
    for lock in "$root"/install/envs/*/requirements.lock; do
        echo "  $(basename "$(dirname "$lock")")" >&2
    done
}
if [ "$#" -ne 1 ]; then usage; exit 2; fi
name="$1"
case "$name" in
    ""|.*|*/*) usage; exit 2 ;;
esac
definition="$root/install/envs/$name"
if [ ! -f "$definition/requirements.lock" ]; then
    echo "Unknown environment '$name'." >&2
    usage
    exit 2
fi
target="$root/env/$name"
if [ -e "$target" ]; then
    if [ -f "$target/.complete" ]; then echo "'$name' is already installed in $target." >&2
    else echo "$target exists but is not complete (an install that failed or is still running)." >&2; fi
    echo "Remove that folder to install it again." >&2
    exit 1
fi

failed() {
    echo "The install of '$name' failed (error above). Remove $target before trying again." >&2
}
trap failed ERR

# 2. A conda environment with only Python and pip.
source "$root/install/conda.sh"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
echo "Installing '$name' in $target"
conda create --yes --quiet --prefix "$target" --override-channels --channel conda-forge \
    "python=$(cat "$definition/python_version")" pip
python="$target/bin/python"

# 3. The locked packages. --no-deps: the lock is complete, so pip must not choose anything itself.
"$python" -m pip install --no-deps --requirement "$definition/requirements.lock"

# 4. Packages that must be compiled. They get the environment's Python as $1.
if [ -f "$definition/build.sh" ]; then bash "$definition/build.sh" "$python"; fi

# 5. Checks: the lock has every dependency, it is what was installed, and the imports work.
"$python" -m pip check
"$python" "$root/install/compare_with_lock.py" "$definition/requirements.lock" > "$target/installed_versions.txt"
(cd "$root" && PYTHONPATH="$root" "$python" "$definition/check.py")

touch "$target/.complete"
echo "Environment '$name' installed in: $target"
echo "Installed versions: $target/installed_versions.txt"
