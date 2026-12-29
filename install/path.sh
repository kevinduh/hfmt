# Activates the environment named by HFMT_ENV: env/<name>/, installed by install/install_env.sh.
#
#   HFMT_ENV=hfmt-core-tfmr-5.18 source install/path.sh     # by hand, in bash or zsh, from the repo root
#
# Sourced by egs/launch.sh and egs/job.sh, which set HFMT_ENV themselves (job.sh: the `env` of the run's
# saved config), and by the recipes. There is no default: without HFMT_ENV it fails, and so must the caller
# (`source ... || exit 1`), since going on would use whatever Python is on PATH.
# System-specific paths: install/conda.sh, and the cluster modules in install/envs/<name>/modules.sh.

HFMT_ROOT=${HFMT_ROOT:-$PWD}
if [ -z "${HFMT_ENV}" ]; then
    echo "path.sh: HFMT_ENV is not set; name an environment of install/envs/" >&2
    return 1
fi
if [ ! -f "${HFMT_ROOT}/env/${HFMT_ENV}/.complete" ]; then
    echo "path.sh: '${HFMT_ENV}' is not installed in ${HFMT_ROOT}/env/; run: bash install/install_env.sh ${HFMT_ENV}" >&2
    return 1
fi
. "${HFMT_ROOT}/install/conda.sh"
conda activate "${HFMT_ROOT}/env/${HFMT_ENV}" || return 1
export PYTHONNOUSERSITE=1       # only the environment's own packages, nothing from ~/.local
# sbatch passes the submitting shell's modules (LD_LIBRARY_PATH) on to the job: drop those that clash with the
# libraries another environment brings, then load this one's.
module unload cuda/toolkit nccl cudnn 2>/dev/null || true
. "${HFMT_ROOT}/install/envs/${HFMT_ENV}/modules.sh"
