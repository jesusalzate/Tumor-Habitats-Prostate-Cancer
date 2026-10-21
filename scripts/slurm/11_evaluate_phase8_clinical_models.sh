#!/bin/bash

#SBATCH --job-name=habitatClinical8
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=artifacts/habitats/prostate_mri_habitats_v1/phase8_clinical_validation/slurm.out
#SBATCH --error=artifacts/habitats/prostate_mri_habitats_v1/phase8_clinical_validation/slurm.err
#SBATCH --open-mode=truncate

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export MPLCONFIGDIR="/tmp/tumor_habitats_mpl_${SLURM_JOB_ID:-manual}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

mkdir -p artifacts/habitats/prostate_mri_habitats_v1/phase8_clinical_validation

python scripts/habitats/extract_phase8_whole_lesion_radiomics.py \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --overwrite
python scripts/habitats/evaluate_phase8_clinical_models.py \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    --overwrite
