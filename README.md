# Intralesional MRI Habitats in Prostate Cancer

Population-level tumour habitats from biparametric prostate MRI (T2-weighted, ADC and
high-b-value DWI). Every voxel of an expert-contoured clinically significant cancer is
assigned to one of three habitats defined once for all patients. The resulting habitat
phenotype (core size, habitat mixture, spatial arrangement) is then tested against
ISUP grade group and against the clinical assessment a urologist already uses
(clinical variables and PI-RADS).

The analysis follows a protocol frozen before any outcome was examined. Every later
change is logged in [`REGISTRO_DESVIACIONES_PROTOCOLO.md`](REGISTRO_DESVIACIONES_PROTOCOLO.md).
The PI-CAI held-out test partition (85 patients) has not been processed.

> Phase reports (`FASE_*.md`), the protocol and the deviation log are currently written
> in Spanish. Code, configuration files, figures and this README are in English.

## Current status (October 2026)

| Question | Result |
|---|---|
| Do reproducible habitats exist? | Yes. Three intensity habitats: bootstrap agreement 0.92, unchanged after removing misregistered cases, and transferable to Prostate158 without refitting. |
| What do they look like? | A compact restricted-diffusion core (H1: lowest ADC, highest high-b-value signal) that is the deepest habitat in 83% of lesions, surrounded by a fragmented rim (H2, H3). |
| Are they reproducible across readers? | The H1 core volume is more reproducible between two readers than the lesion volume itself (log-ICC 0.98 vs 0.89). Rim habitats depend on the contour. |
| Are they associated with grade? | Weakly, and only in peripheral-zone lesions with lesion-level grades (H1 share vs ISUP, ρ ≈ 0.28). |
| Do they add to clinical variables + PI-RADS? | No. ISUP ≥3: AUC 0.61 → 0.58; ISUP ≥4: 0.65 → 0.62. Relative ADC does not add either. |
| Main limitations | Reference grades are 98% biopsy-based; about half are patient-level; one annotation set has poor contour–diffusion correspondence (25%); no histological validation yet. |

The manuscript draft and its figures are generated from the outputs described below
(`reports/habitats_paper/figures/`).

## Repository structure

```text
configs/habitats/        Frozen YAML protocols for every phase (with SHA-256 files)
configs/radiomics/       PyRadiomics parameter files (lesion- and voxel-level)
scripts/habitats/        Pipeline, validation, analysis and figure scripts
scripts/radiomics/       Original lesion/voxel radiomics extraction
scripts/slurm/           Batch scripts for the cluster (Slurm)
tests/                   Unit tests for phases 1-8
corregistro/             Web app used for the visual review of ADC/HBV alignment
notebooks/               Exploratory notebooks (registration QC, preprocessing)
replica_fase_4/          Independent re-implementation of phase 4 used as a cross-check
reports/habitats_paper/  Manuscript figures (PNG/PDF) and the editable draw.io Figure 1
.claude/skills/          Agent skills used for analysis, figures and writing (see SOURCE.md)
FASE_*.md                Phase reports (Spanish)
```

Data and large intermediate outputs (`artifacts/`, HDF5 containers and NIfTI images) are
not versioned.

## Data

- **PI-CAI public training set**: 1,500 bpMRI examinations from three centres. Images are
  expected under `PICAI_DATA_ROOT` (default `/projects/ceib/data_picai`).
- **Labels and clinical data**: the official `DIAGNijmegen/picai_labels` repository,
  verified against commit `ce4a472` (July 2026). This includes the human expert
  annotations (legacy, with lesion-level ISUP; Pooch25, binary with patient-level ISUP),
  PI-RADS and zonal segmentations.
- **Prostate158**: external technical cohort. ADC-based tumour contours from two readers
  and T2W contours from reader 1.
- **TCIA / NCI IDC** (external validation): QIN-PROSTATE-Repeatability (test–retest) and
  Prostate Fused-MRI-Pathology (histology registered to MRI).

## Pipeline

| Phase | Purpose | Main script | Config | Report |
|---|---|---|---|---|
| 1 | Cohort manifest, patient-level split, lesion enumeration | `prepare_case_manifest.py`, `enumerate_lesion_manifest.py` | `protocol_v1.yaml` | `FASE_1_*.md` |
| 2 | Image and mask quality control | `compute_phase2_qc_metrics.py`, `apply_phase2_qc_rules.py` | `phase2_qc_v1_1.yaml` | `FASE_2_*.md` |
| 3 | Common 1×1×3 mm T2W grid (physical identity transform) | `register_phase3_multimodal.py` | `phase3_registration_v1_2.yaml` | `FASE_3_*.md` |
| 4 | N4 (T2W), clipping, robust z-score within the gland | `preprocess_phase4_modalities.py` | `phase4_preprocessing_v1.yaml` | `FASE_4_*.md` |
| 5 | Voxel feature panels: A (intensities), B (+ local radiomics) | `build_phase5_feature_panels.py` | `phase5_feature_panels_v1.yaml` | `FASE_5_*.md` |
| 6 | Feature selection and global k-means habitat discovery | `discover_phase6_habitats.py` | `phase6_habitat_discovery_v1_3.yaml` | `FASE_6_*.md` |
| 7 | Habitat maps and lesion descriptors | `reconstruct_phase7_habitat_maps.py` | `phase7_habitat_maps_v1_3.yaml` | `FASE_7_*.md` |
| 8 | High-dimensional clinical models vs whole-lesion radiomics | `evaluate_phase8_clinical_models.py` | `phase8_clinical_validation_v1.yaml` | `FASE_8_*.md` |
| 8b | Prespecified focused models, registration-clean cohort | `evaluate_phase8b_focused_models.py` | `phase8b_*.yaml` | `FASE_8B_*.md` |
| 8c | Contour robustness, zone, H1 core and ISUP ≥4 | `analyze_contour_robustness.py`, `explore_zone_specific_habitats.py` | `phase8c_*.yaml` | `FASE_8C_*.md` |
| 9 | External validation: test–retest and histology | `external_validation_habitats.py` | — | `FASE_9_*.md` |

Variant `v1_3` refits phases 6–7 without the 52 development cases whose ADC/HBV alignment
was rejected at visual review (`registration_review_exclusions.csv`). Each phase writes a
`validation_summary.json`.

Additional quality-control tools:
- `measure_lesion_dwi_offset.py`: correspondence between the lesion contour and the lesion on ADC/HBV.
- `render_mask_correspondence_review.py`: PDF for manual review of that correspondence.
- `render_habitat_overlays.py`: habitat maps over T2W/ADC/HBV.

## Setup

```bash
module load Python/3.11.5-GCCcore-11.2.0           # on the CEIB cluster
python -m venv .venv && source .venv/bin/activate   # or the shared radiomics environment
pip install -r requirements.txt
export PICAI_DATA_ROOT=/path/to/data_picai
```

## Running

Phases 1–7 on the cluster, from the repository root:

```bash
sbatch scripts/slurm/prepare_habitat_manifest.sh
sbatch scripts/slurm/02_compute_phase2_qc.sh
sbatch scripts/slurm/03_render_phase2_overlays.sh
sbatch scripts/slurm/04_register_phase3.sh
sbatch scripts/slurm/05_phase3_qc.sh
sbatch scripts/slurm/06_preprocess_phase4.sh
sbatch scripts/slurm/07_build_phase5_feature_panels.sh
sbatch scripts/slurm/08_discover_phase6_habitats.sh
sbatch scripts/slurm/09_reconstruct_phase7_habitat_maps.sh
```

Registration-clean variant (phases 6–7), using the generic variant runner:

```bash
BASE=artifacts/habitats/prostate_mri_habitats_v1_3
sbatch --output=$BASE/slurm.out --error=$BASE/slurm.err \
  --export=ALL,START_PHASE=6,PHASE5_CONFIG=configs/habitats/phase5_feature_panels_v1.yaml,PHASE5_OUTPUT=artifacts/habitats/prostate_mri_habitats_v1/phase5_feature_panels,PHASE6_CONFIG=configs/habitats/phase6_habitat_discovery_v1_3.yaml,PHASE6_OUTPUT=$BASE/phase6_habitat_discovery,PHASE7_CONFIG=configs/habitats/phase7_habitat_maps_v1_3.yaml,PHASE7_OUTPUT=$BASE/phase7_habitat_maps \
  scripts/slurm/10_run_habitat_variant.sh
```

Clinical analyses and robustness (each takes a few minutes):

```bash
sbatch scripts/slurm/11_evaluate_phase8_clinical_models.sh
python scripts/habitats/evaluate_phase8b_focused_models.py --overwrite
python scripts/habitats/evaluate_phase8b_focused_models.py --config configs/habitats/phase8b_sensitivity_high_quality_v1.yaml --overwrite
python scripts/habitats/evaluate_phase8b_focused_models.py --config configs/habitats/phase8b_sensitivity_legacy_v1.yaml --overwrite
python scripts/habitats/evaluate_phase8b_focused_models.py --config configs/habitats/phase8c_core_zone_v1.yaml --overwrite
python scripts/habitats/evaluate_phase8b_focused_models.py --config configs/habitats/phase8c_core_zone_legacy_v1.yaml --overwrite
python scripts/habitats/measure_lesion_dwi_offset.py --max-inplane-voxels 10
python scripts/habitats/analyze_contour_robustness.py
python scripts/habitats/explore_zone_specific_habitats.py
```

Manuscript figures:

```bash
python scripts/habitats/make_figure1_drawio.py --output-dir reports/habitats_paper/figures
python scripts/habitats/make_paper_figures.py
```

Tests (requires `pytest`):

```bash
python -m pytest tests
```

## Visual review app

`corregistro/` contains a FastAPI backend (`server.py`, `core.py`) and a Vite front end used
to review, case by case, whether ADC and HBV align with T2W. Decisions are stored in
`corregistro/registro_revision.db` (bit-coded: 1 = identity accepted, 2 = registration
accepted); `registro_revision_leyenda.txt` explains the coding.

## TODO

**Data and quality control**
- [ ] Finish the visual registration review of the remaining 20 development cases.
- [ ] Recontour, or flag, lesions whose contour does not match the lesion on ADC/HBV, prioritising the Pooch25 annotation set.

**Validation**
- [ ] Download the Prostate Fused-MRI-Pathology pathology package (Aspera, 76.8 GB) and rebuild histology maps for the patients with DWI; test whether H1 overlaps histological cancer.
- [ ] Find a test–retest cohort with larger or PI-RADS ≥4 lesions to measure H1 core repeatability (QIN-PROSTATE-Repeatability lesions are too small).
- [ ] Set up a local cohort with radical prostatectomy whole-mount histology, biopsy core coordinates and contours drawn on ADC.
- [ ] Freeze a final model (intensity habitats, H1 core volume, peripheral-zone focus) and evaluate the PI-CAI held-out test partition once.

**Clinical questions**
- [ ] Test whether targeting the H1 core improves detection of the highest grade at biopsy.
- [ ] Study H1 core change over time in active surveillance.

**Manuscript**
- [ ] Verify that every citation supports its sentence; complete funding, conflicts of interest and author contributions.
- [ ] Translate the phase reports (`FASE_*.md`), protocol and deviation log to English.

**Engineering**
- [ ] Add `pytest` to the environment, extend tests to phases 8b/8c and the robustness scripts, and run them in CI.
- [ ] Retire the legacy clustering scripts (`build_dataset_clustering.py`, `analyze_adc_dwi_results.py`) or move them to a `legacy/` folder.
- [ ] Replace hard-coded cluster paths with configuration or environment variables.

## License

MIT (see `LICENSE`). The imaging datasets keep their own licences (PI-CAI, Prostate158 and TCIA collections).
