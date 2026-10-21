#!/bin/bash

#SBATCH --job-name=habitatPre4
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=artifacts/habitats/prostate_mri_habitats_v1/phase4_preprocessing/slurm.out
#SBATCH --error=artifacts/habitats/prostate_mri_habitats_v1/phase4_preprocessing/slurm.err
#SBATCH --open-mode=truncate

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export MPLCONFIGDIR="/tmp/tumor_habitats_mpl_${SLURM_JOB_ID:-manual}"
export HDF5_USE_FILE_LOCKING=FALSE

python scripts/habitats/prepare_case_manifest.py --overwrite
python scripts/habitats/enumerate_lesion_manifest.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/validate_phase1_manifest.py

python scripts/habitats/compute_phase2_qc_metrics.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/apply_phase2_qc_rules.py --overwrite
python scripts/habitats/render_phase2_qc_overlays.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/validate_phase2_qc.py
python scripts/habitats/record_phase2_visual_review.py
python scripts/habitats/validate_phase2_qc.py

python scripts/habitats/register_phase3_multimodal.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/evaluate_phase3_registration.py --overwrite
python scripts/habitats/render_phase3_qc_overlays.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/validate_phase3_registration.py

python scripts/habitats/preprocess_phase4_modalities.py --overwrite
python scripts/habitats/validate_phase4_preprocessing.py
