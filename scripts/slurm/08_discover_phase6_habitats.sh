#!/bin/bash

#SBATCH --job-name=habitatDisc6
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=artifacts/habitats/prostate_mri_habitats_v1/phase6_habitat_discovery/slurm.out
#SBATCH --error=artifacts/habitats/prostate_mri_habitats_v1/phase6_habitat_discovery/slurm.err
#SBATCH --open-mode=truncate

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export MPLCONFIGDIR="/tmp/tumor_habitats_mpl_${SLURM_JOB_ID:-manual}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p artifacts/habitats/prostate_mri_habitats_v1/phase6_habitat_discovery

python scripts/habitats/discover_phase6_habitats.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/validate_phase6_habitats.py
