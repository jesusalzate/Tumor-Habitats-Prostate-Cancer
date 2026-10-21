#!/bin/bash

#SBATCH --job-name=habitatManifest
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=habitatManifest.out
#SBATCH --error=habitatManifest.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

PROTOCOL_ID="prostate_mri_habitats_v1"
OUTPUT_DIR="artifacts/habitats/${PROTOCOL_ID}"

if [[ ! -f "${OUTPUT_DIR}/case_manifest.csv" || ! -f "${OUTPUT_DIR}/splits.json" ]]; then
    python scripts/habitats/prepare_case_manifest.py
fi

python scripts/habitats/enumerate_lesion_manifest.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}" \
    --overwrite

python scripts/habitats/validate_phase1_manifest.py
