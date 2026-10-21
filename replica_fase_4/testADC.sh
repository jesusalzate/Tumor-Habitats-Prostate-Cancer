#!/bin/bash

#SBATCH --job-name=testADC
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=4
#SBATCH --mem=150G
#SBATCH --output=testADC.out
#SBATCH --error=testADC.err

set -euo pipefail

# Carga la misma versión de Python utilizada por el resto del pipeline.
module load Python/3.11.5-GCCcore-11.2.0

# Activa el entorno que contiene NumPy, pandas, PyYAML y SimpleITK.
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

# Detecta la raíz tanto si sbatch se ejecuta desde la raíz del repositorio como
# si se ejecuta desde replica_fase_4/. Evita construir una ruta duplicada.
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"

if [[ -f "${SUBMIT_DIR}/replica_fase_4/testADC.py" ]]; then
    PROJECT_ROOT="${SUBMIT_DIR}"
elif [[ -f "${SUBMIT_DIR}/testADC.py" ]] \
    && [[ "$(basename "${SUBMIT_DIR}")" == "replica_fase_4" ]]; then
    PROJECT_ROOT="$(cd "${SUBMIT_DIR}/.." && pwd)"
else
    echo "ERROR: no se encontró replica_fase_4/testADC.py desde ${SUBMIT_DIR}." >&2
    exit 1
fi

cd "${PROJECT_ROOT}"

# testADC.py es secuencial y no admite --workers. Los cuatro CPU quedan
# disponibles para las bibliotecas numéricas utilizadas por el proceso.
python replica_fase_4/testADC.py \
    --project-root "${PROJECT_ROOT}" \
    --patients 10 \
    --seed 42
