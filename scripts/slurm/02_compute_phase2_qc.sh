#!/bin/bash

#SBATCH --job-name=habitatQC2
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=habitatQC2.out
#SBATCH --error=habitatQC2.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

python scripts/habitats/compute_phase2_qc_metrics.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite
