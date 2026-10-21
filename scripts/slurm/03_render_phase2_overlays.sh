#!/bin/bash

#SBATCH --job-name=habitatQC2png
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=habitatQC2png.out
#SBATCH --error=habitatQC2png.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

python scripts/habitats/render_phase2_qc_overlays.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
