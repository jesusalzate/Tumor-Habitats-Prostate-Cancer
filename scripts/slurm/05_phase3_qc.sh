#!/bin/bash

#SBATCH --job-name=habitatReg3QC
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=habitatReg3QC.out
#SBATCH --error=habitatReg3QC.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

python scripts/habitats/evaluate_phase3_registration.py --overwrite
python scripts/habitats/render_phase3_qc_overlays.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
python scripts/habitats/validate_phase3_registration.py
