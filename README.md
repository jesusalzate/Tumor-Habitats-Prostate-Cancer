# Tumor Habitats in Prostate Cancer

Focused workflow for prostate cancer tumor-habitat analysis from lesion-based and voxel-based radiomics.

## Project Contents

- `artifacts/dataset_prostate.csv`: cohort metadata and image/mask paths.
- `configs/radiomics/lesion/`: PyRadiomics settings for lesion-level feature extraction.
- `configs/radiomics/voxel/`: PyRadiomics settings for voxel-level maps used in habitat clustering.
- `scripts/radiomics/extract_radiomics_lesion.py`: extracts one feature row per patient/modality inside the csPCa lesion mask.
- `scripts/radiomics/extract_radiomics_lesion_voxel.py`: extracts voxel-level radiomics maps per patient/modality.
- `scripts/habitats/build_dataset_clustering.py`: joins T2, ADC, and DWI voxel maps into a clustering-ready dataset.
- `scripts/slurm/`: batch scripts for cluster execution.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The scripts default to the PICAI image root used in the original project:

```bash
PICAI_DATA_ROOT=/projects/ceib/data_picai
```

Override it when needed:

```bash
export PICAI_DATA_ROOT=/path/to/data_picai
```

## Run Locally

Lesion-level radiomics:

```bash
python scripts/radiomics/extract_radiomics_lesion.py
```

Voxel-level radiomics:

```bash
python scripts/radiomics/extract_radiomics_lesion_voxel.py
```

Build the clustering dataset:

```bash
python scripts/habitats/build_dataset_clustering.py
```

## Useful Environment Variables

- `PICAI_DATA_ROOT`: root directory containing PICAI images and labels.
- `INPUT_CSV`: cohort CSV. Defaults to `artifacts/dataset_prostate.csv`.
- `LESION_RADIOMICS_OUTPUT_DIR`: lesion-level feature output directory.
- `VOXEL_RADIOMICS_OUTPUT_DIR`: voxel-map output directory.
- `HABITAT_DATASET_OUTPUT`: clustering dataset CSV output path.
- `N_PATIENTS`: number of patients sampled for clustering dataset construction.

## Cluster Execution

Submit the batch scripts from the repository root:

```bash
sbatch scripts/slurm/extract_lesion_radiomics.sh
sbatch scripts/slurm/extract_voxel_radiomics.sh
sbatch scripts/slurm/build_dataset_clustering.sh
```
