#!/bin/bash

#SBATCH --job-name=habitatVariant
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G

set -euo pipefail

: "${PHASE5_CONFIG:?Set PHASE5_CONFIG}"
: "${PHASE5_OUTPUT:?Set PHASE5_OUTPUT}"
: "${PHASE6_CONFIG:?Set PHASE6_CONFIG}"
: "${PHASE6_OUTPUT:?Set PHASE6_OUTPUT}"
: "${PHASE7_CONFIG:?Set PHASE7_CONFIG}"
: "${PHASE7_OUTPUT:?Set PHASE7_OUTPUT}"

START_PHASE="${START_PHASE:-5}"
if [[ ! "${START_PHASE}" =~ ^[567]$ ]]; then
    echo "START_PHASE must be 5, 6, or 7; got '${START_PHASE}'" >&2
    exit 2
fi

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export MPLCONFIGDIR="/tmp/tumor_habitats_mpl_${SLURM_JOB_ID:-manual}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "${PHASE5_OUTPUT}" "${PHASE6_OUTPUT}" "${PHASE7_OUTPUT}"

if (( START_PHASE <= 5 )); then
    python scripts/habitats/build_phase5_feature_panels.py \
        --config "${PHASE5_CONFIG}" \
        --output-dir "${PHASE5_OUTPUT}" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" \
        --overwrite
    python scripts/habitats/validate_phase5_feature_panels.py \
        --config "${PHASE5_CONFIG}" \
        --output-dir "${PHASE5_OUTPUT}"
fi

if (( START_PHASE <= 6 )); then
    python scripts/habitats/discover_phase6_habitats.py \
        --config "${PHASE6_CONFIG}" \
        --output-dir "${PHASE6_OUTPUT}" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" \
        --overwrite
    python scripts/habitats/validate_phase6_habitats.py \
        --config "${PHASE6_CONFIG}" \
        --output-dir "${PHASE6_OUTPUT}"
fi

if (( START_PHASE <= 7 )); then
    python scripts/habitats/reconstruct_phase7_habitat_maps.py \
        --config "${PHASE7_CONFIG}" \
        --output-dir "${PHASE7_OUTPUT}" \
        --workers "${SLURM_CPUS_PER_TASK:-4}" \
        --overwrite
    python scripts/habitats/validate_phase7_habitat_maps.py \
        --config "${PHASE7_CONFIG}" \
        --output-dir "${PHASE7_OUTPUT}"
fi
