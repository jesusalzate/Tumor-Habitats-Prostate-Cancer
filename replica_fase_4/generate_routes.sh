#!/bin/bash

#SBATCH --job-name=replicafase4generarrutas
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=replicafase4generarrutas.out
#SBATCH --error=replicafase4generarrutas.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${PROJECT_ROOT}"

python replica_fase_4/generate_routes.py \
    --workers "${SLURM_CPUS_PER_TASK:-4}"
