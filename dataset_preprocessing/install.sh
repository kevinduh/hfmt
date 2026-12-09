#!/bin/bash
# Create one conda environment of the dataset preprocessing pipeline (feature 17).
#
#   bash dataset_preprocessing/install.sh <cpu|comet_quality|laser_similarity|labse_similarity>
#
# cpu: the environment shared by the CPU steps (length_statistics, deduplicate, language_id) and by
#      ingest, filter, report and subset. Defined in core/environment.yaml.
# comet_quality, laser_similarity, labse_similarity: one environment per GPU step, defined in
#      steps/<name>/environment.yaml.
#
# The environment is created in the env/ folder next to its environment.yaml, or in
# $HFMT_PREPROCESS_ENV_ROOT/<name>/ when that variable is set (local_setting.sh). The pipeline
# activates environments by this path, so they have no names to collide or to remember.
#
# It refuses an unknown name and a folder that already exists; to reinstall, remove that folder.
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

# Per-machine settings: HFMT_PREPROCESS_ENV_ROOT and HFMT_PREPROCESS_CONDA_SH are read here.
if [ -f "$here/local_setting.sh" ]; then
    source "$here/local_setting.sh"
fi

if [ "$name" = "cpu" ]; then
    definition="$here/core/environment.yaml"
else
    definition="$here/steps/$name/environment.yaml"
fi
if [ ! -f "$definition" ]; then
    echo "No environment definition at $definition: this step has not been added yet." >&2
    exit 1
fi

if [ -n "${HFMT_PREPROCESS_ENV_ROOT:-}" ]; then
    target="$HFMT_PREPROCESS_ENV_ROOT/$name"
else
    target="$(dirname "$definition")/env"
fi
if [ -e "$target" ]; then
    echo "The environment '$name' already exists at $target." >&2
    echo "Remove that folder to reinstall it." >&2
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    if [ -z "${HFMT_PREPROCESS_CONDA_SH:-}" ] || [ ! -f "$HFMT_PREPROCESS_CONDA_SH" ]; then
        echo "conda is not on PATH. Set HFMT_PREPROCESS_CONDA_SH in $here/local_setting.sh" >&2
        echo "to conda's etc/profile.d/conda.sh (see local_setting.sh.example)." >&2
        exit 1
    fi
    source "$HFMT_PREPROCESS_CONDA_SH"
fi

echo "Creating the environment '$name' from $definition"
echo "  in $target"
mkdir -p "$(dirname "$target")"
if ! conda env create --prefix "$target" --file "$definition"; then
    echo "The install failed. Remove $target before trying again." >&2
    exit 1
fi

# What was actually installed, next to the environment (the definitions give ranges for some packages).
"$target/bin/python" -m pip freeze > "$target/installed_versions.txt"
echo "Environment '$name' installed in: $target"
echo "Installed versions: $target/installed_versions.txt"
