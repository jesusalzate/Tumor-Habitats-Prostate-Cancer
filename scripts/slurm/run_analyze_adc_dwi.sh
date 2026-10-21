#!/bin/bash
#SBATCH --job-name=interpretADCDWI
#SBATCH --partition=gpuceib
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --output=interpretADCDWI_%j.out
#SBATCH --error=interpretADCDWI_%j.err

set -euo pipefail

module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# El script visual vive en el proyecto nuevo.
SCRIPT_DIR="/home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer/scripts/habitats"
ANALYSIS_SCRIPT="${SCRIPT_DIR}/analyze_adc_dwi_results.py"

# El dataset y los resultados de K-Means viven en el proyecto de radiomics.
BASE_DIR="/home/jaalzate/Projects/Radiomics-Prostate-Cancer/train/radiomics/clustering_voxels_lesions/artifacts/test_10_patients_adc_dwi"
DATASET="${BASE_DIR}/voxel_dataset_adc_dwi_10.csv"
KMEANS_DIR="${BASE_DIR}/kmeans_habitats"

# El informe se guarda en el proyecto nuevo, como solicitaste.
REPORT_DIR="/home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer/scripts/habitats/visual_report"

echo "ANALYSIS_SCRIPT=${ANALYSIS_SCRIPT}"
echo "DATASET=${DATASET}"
echo "KMEANS_DIR=${KMEANS_DIR}"
echo "REPORT_DIR=${REPORT_DIR}"

if [[ ! -f "${ANALYSIS_SCRIPT}" ]]; then
    echo "ERROR: no existe el script Python: ${ANALYSIS_SCRIPT}" >&2
    exit 1
fi

if [[ ! -f "${DATASET}" ]]; then
    echo "ERROR: no existe el dataset: ${DATASET}" >&2
    exit 1
fi

if [[ ! -d "${KMEANS_DIR}" ]]; then
    echo "ERROR: no existe el directorio K-Means: ${KMEANS_DIR}" >&2
    exit 1
fi

if [[ ! -f "${KMEANS_DIR}/metrics.json" ]]; then
    echo "ERROR: no existe metrics.json en: ${KMEANS_DIR}" >&2
    exit 1
fi

if [[ ! -f "${KMEANS_DIR}/voxel_cluster_assignments.csv" ]]; then
    echo "ERROR: no existe voxel_cluster_assignments.csv en: ${KMEANS_DIR}" >&2
    exit 1
fi

if [[ ! -f "${KMEANS_DIR}/patient_cluster_counts.csv" ]]; then
    echo "ERROR: no existe patient_cluster_counts.csv en: ${KMEANS_DIR}" >&2
    exit 1
fi

mkdir -p "$(dirname "${REPORT_DIR}")"
rm -rf "${REPORT_DIR}"

python "${ANALYSIS_SCRIPT}" \
    --dataset "${DATASET}" \
    --kmeans-dir "${KMEANS_DIR}" \
    --output-dir "${REPORT_DIR}" \
    --expected-patients 10 \
    --max-analysis-rows 20000 \
    --k-min 2 \
    --k-max 6 \
    --metric-sample-size 5000 \
    --top-features 20 \
    --random-state 42