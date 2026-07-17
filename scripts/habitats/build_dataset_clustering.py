#!/usr/bin/env python3
"""
Construcción del dataset voxel-based para Habitat Clustering.

Estructura esperada:

lesion_voxel/
    patient_001/
        T2.csv
        ADC.csv
        DWI.csv

Salida:

artifacts/
    voxel_dataset.csv
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

###############################################################################
# CONFIGURACIÓN
###############################################################################

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROOT_DIR = Path(
    os.environ.get(
        "VOXEL_RADIOMICS_OUTPUT_DIR",
        PROJECT_ROOT / "artifacts" / "lesion_voxel"
    )
)

INPUT_CSV = os.environ.get(
    "INPUT_CSV",
    PROJECT_ROOT / "artifacts" / "dataset_prostate.csv"
)

OUTPUT_DATASET = os.environ.get(
    "HABITAT_DATASET_OUTPUT",
    PROJECT_ROOT / "artifacts" / "voxel_dataset.csv"
)

N_PATIENTS = int(os.environ.get("N_PATIENTS", "50"))

RANDOM_STATE = 42

###############################################################################
# CARGAR PACIENTES
###############################################################################

df = pd.read_csv(INPUT_CSV)

preselect_patients = os.listdir(ROOT_DIR)
print(preselect_patients)

df = df[df["case_csPCa"] == 1]
df["patient_id"] = df["patient_id"].astype(str)
df = df[df["patient_id"].isin(preselect_patients)]


df = df.sample(
    n=min(N_PATIENTS, len(df)),
    random_state=RANDOM_STATE
).reset_index(drop=True)

print(f"Pacientes seleccionados: {len(df)}")
###############################################################################
# CONSTRUCCIÓN DATASET
###############################################################################

dataset = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    patient = str(row["patient_id"])

    patient_dir = ROOT_DIR / patient

    t2_file = patient_dir / "T2.csv"
    adc_file = patient_dir / "ADC.csv"
    dwi_file = patient_dir / "DWI.csv"

    if not (
        t2_file.exists()
        and adc_file.exists()
        and dwi_file.exists()
    ):
        print(f"Paciente {patient}: modalidad faltante.")
        continue

    try:

        #######################################################################
        # Leer modalidades
        #######################################################################

        t2 = pd.read_csv(t2_file)
        adc = pd.read_csv(adc_file)
        dwi = pd.read_csv(dwi_file)

        #######################################################################
        # Prefijos
        #######################################################################

        t2 = t2.add_prefix("T2_")
        adc = adc.add_prefix("ADC_")
        dwi = dwi.add_prefix("DWI_")

        #######################################################################
        # Fusionar modalidades
        #######################################################################

        patient_df = pd.concat(
            [t2, adc, dwi],
            axis=1
        )

        #######################################################################
        # Limpiar (Se añade 0 y 0.0 ya que PyRadiomics los usa como nulos)
        #######################################################################

        patient_df.replace(
            [np.inf, -np.inf, 0, 0.0],
            np.nan,
            inplace=True
        )

        patient_df.dropna(inplace=True)

        #######################################################################
        # Agregar paciente
        #######################################################################

        patient_df["patient_id"] = patient

        dataset.append(patient_df)

        print(
            f"{patient}: {len(patient_df)} voxeles válidos"
        )

    except Exception as e:

        print(patient, e)

###############################################################################
# CONCATENAR
###############################################################################

dataset = pd.concat(
    dataset,
    ignore_index=True
)

print()

print("===================================")
print("Dataset construido")
print(dataset.shape)
print("===================================")

###############################################################################
# GUARDAR
###############################################################################

os.makedirs(
    os.path.dirname(OUTPUT_DATASET),
    exist_ok=True
)

dataset.to_csv(
    OUTPUT_DATASET,
    index=False
)

print(f"Guardado en {OUTPUT_DATASET}")
