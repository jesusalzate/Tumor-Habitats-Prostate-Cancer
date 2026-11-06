#!/bin/bash

#SBATCH --job-name=radiomicsR1
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=artifacts/habitats/radiomics_v2/r1_multiscale/slurm.out
#SBATCH --error=artifacts/habitats/radiomics_v2/r1_multiscale/slurm.err
#SBATCH --open-mode=truncate

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export MPLCONFIGDIR="/tmp/tumor_habitats_mpl_${SLURM_JOB_ID:-manual}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1

mkdir -p artifacts/habitats/radiomics_v2/r1_multiscale

python scripts/habitats/radiomics_v2_r1.py all --workers "${SLURM_CPUS_PER_TASK:-8}"
