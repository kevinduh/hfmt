#!/bin/bash
# Create one conda environment of the dataset preprocessing pipeline.
#
#   bash dataset_preprocessing/install.sh <cpu|comet_quality|laser_similarity|labse_similarity>
#
# cpu: the environment shared by the CPU steps and by ingest, filter, report, serve and subset.
#      Defined in core/environment.yaml.
# comet_quality, laser_similarity, labse_similarity: one environment per GPU step, defined in
#      steps/<name>/environment.yaml.
#
# The environment is created in the env/ folder next to its environment.yaml (git-ignored); the
# pipeline uses environments by this path. It needs the conda command, and refuses an unknown name
# and a folder that already exists: to reinstall, remove that folder.
#
# The install sees only the new environment, as job.sh does: pip counts a package in ~/.local or on
# PYTHONPATH as installed and leaves it out of the environment, where a job then cannot import it.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
names="cpu comet_quality laser_similarity labse_similarity"

usage() {
    echo "Usage: bash dataset_preprocessing/install.sh <${names// /|}>" >&2
}

if [ "$#" -ne 1 ]; then
    usage
    exit 2
fi
name="$1"
case " $names " in
    *" $name "*) ;;
    *)
        echo "Unknown environment '$name'." >&2
        usage
        exit 2
        ;;
esac

if [ "$name" = "cpu" ]; then
    definition="$here/core/environment.yaml"
else
    definition="$here/steps/$name/environment.yaml"
fi
if [ ! -f "$definition" ]; then
    echo "No environment definition at $definition: this step has not been added yet." >&2
    exit 1
fi

target="$(dirname "$definition")/env"
if [ -e "$target" ]; then
    echo "The environment '$name' already exists at $target." >&2
    echo "Remove that folder to reinstall it." >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "The conda command is not available in this shell. Make it available first, for example" >&2
    echo "with: source install/path.sh" >&2
    exit 1
fi

echo "Creating the environment '$name' from $definition"
echo "  in $target"
mkdir -p "$(dirname "$target")"
# Only the environment's own packages, as in job.sh.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
if ! conda env create --prefix "$target" --file "$definition"; then
    echo "The install failed. Remove $target before trying again." >&2
    exit 1
fi

# A job starts by importing the worker: it must import with the environment's packages alone.
if ! (cd "$here/.." && "$target/bin/python" -c "import dataset_preprocessing.core.worker"); then
    echo "The environment was created, but the core does not import in it (error above):" >&2
    echo "a package of core/requirements.txt is missing. Remove $target before trying again." >&2
    exit 1
fi

# What was actually installed, next to the environment (the definitions give ranges for some packages).
"$target/bin/python" -m pip freeze > "$target/installed_versions.txt"
echo "Environment '$name' installed in: $target"
echo "Installed versions: $target/installed_versions.txt"
