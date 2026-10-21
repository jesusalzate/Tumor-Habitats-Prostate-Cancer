#!/usr/bin/env python3
"""Test independiente del pipeline DWI-HBV de la fase 4.

Este archivo no reemplaza los tests de T2W o ADC. Ejecuta únicamente:

1. Validación geométrica de HBV y máscaras.
2. ROI = whole_gland_mask AND multimodal_valid_mask.
3. Clipping percentil 0.5–99.5.
4. Normalización mediante z-score robusto.
5. Validación de la salida HBV normalizada.

HBV no recibe N4 y este test no intenta inferir el b-value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from preprocess.clipping import clip_intensity
from preprocess.normalization import robust_zscore
from preprocess.roi import build_normalization_roi


__test__ = False

# ============================================================
# CONFIGURACIÓN
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MANIFEST_PATH = SCRIPT_DIR / "phase3_case_manifest.csv"
OUTPUT_DIR = SCRIPT_DIR / "tmp_test_dwi"

RANDOM_SEED = 42
N_PATIENTS = 10
LOWER_PERCENTILE = 0.5
UPPER_PERCENTILE = 99.5

PATH_COLUMN_ALIASES = {
    "hbv": ("hbv_path", "output_hbv_path"),
    "lesion": ("lesion_path", "output_lesion_path"),
    "gland": ("gland_path", "output_gland_path"),
    "valid": ("valid_path", "output_valid_path"),
}


# ============================================================
# UTILIDADES
# ============================================================

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def resolve_path(project_root: Path, value: Any) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else project_root / path


def find_path_column(manifest: pd.DataFrame, logical_name: str) -> str:
    for candidate in PATH_COLUMN_ALIASES[logical_name]:
        if candidate in manifest.columns:
            return candidate
    expected = " o ".join(PATH_COLUMN_ALIASES[logical_name])
    raise ValueError(f"El manifest no contiene {expected}.")


def read_image(project_root: Path, value: Any) -> sitk.Image:
    path = resolve_path(project_root, value)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    return sitk.ReadImage(str(path))


def save_image(image: sitk.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)


def binary_array(image: sitk.Image) -> np.ndarray:
    return np.asarray(sitk.GetArrayFromImage(image)) > 0


def same_geometry(first: sitk.Image, second: sitk.Image) -> bool:
    return (
        first.GetSize() == second.GetSize()
        and np.allclose(first.GetSpacing(), second.GetSpacing(), atol=1e-6, rtol=0)
        and np.allclose(first.GetOrigin(), second.GetOrigin(), atol=1e-6, rtol=0)
        and np.allclose(
            first.GetDirection(),
            second.GetDirection(),
            atol=1e-6,
            rtol=0,
        )
    )


def robust_scale(values: np.ndarray) -> tuple[float, str]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    mad_scale = 1.4826 * mad

    if np.isfinite(mad_scale) and mad_scale > 0:
        return float(mad_scale), "MAD"

    q25, q75 = np.percentile(values, [25, 75])
    return float((q75 - q25) / 1.349), "IQR"


# ============================================================
# SELECCIÓN DE CASOS
# ============================================================

def select_test_cases(
    manifest_path: Path,
    patient_count: int,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No existe el manifest: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    require("case_id" in manifest.columns, "El manifest no contiene case_id.")
    require(manifest["case_id"].is_unique, "El manifest contiene case_id duplicados.")

    for logical_name in PATH_COLUMN_ALIASES:
        find_path_column(manifest, logical_name)

    if patient_count == 0:
        selected = manifest.copy()
    else:
        require(patient_count > 0, "patients debe ser 0 o un entero positivo.")
        require(
            len(manifest) >= patient_count,
            f"El manifest solo contiene {len(manifest)} casos.",
        )
        selected = manifest.sample(n=patient_count, random_state=random_seed)

    selected = selected.sort_values("case_id").reset_index(drop=True)
    return manifest, selected


# ============================================================
# CARGA Y VALIDACIÓN DE ENTRADAS DWI-HBV
# ============================================================

def load_dwi_case(
    row: pd.Series,
    manifest: pd.DataFrame,
    project_root: Path,
) -> dict[str, sitk.Image]:
    images = {
        name: read_image(project_root, row[find_path_column(manifest, name)])
        for name in PATH_COLUMN_ALIASES
    }

    hbv = images["hbv"]
    require(
        all(same_geometry(hbv, image) for image in images.values()),
        f"{row['case_id']}: HBV y las máscaras no comparten geometría exacta.",
    )
    return images


def build_dwi_masks(
    case_id: str,
    images: dict[str, sitk.Image],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gland = binary_array(images["gland"])
    valid = binary_array(images["valid"])
    lesion = binary_array(images["lesion"])

    require(gland.any(), f"{case_id}: whole_gland_mask está vacía.")
    require(valid.any(), f"{case_id}: multimodal_valid_mask está vacía.")
    require(lesion.any(), f"{case_id}: lesion_mask está vacía.")
    require(
        np.all(valid[lesion]),
        f"{case_id}: la lesión no está totalmente dentro de la máscara válida.",
    )

    roi_image = build_normalization_roi(
        whole_gland_mask=images["gland"],
        multimodal_valid_mask=images["valid"],
    )
    require(
        same_geometry(images["hbv"], roi_image),
        f"{case_id}: la ROI de normalización cambió la geometría.",
    )

    normalization_roi = binary_array(roi_image)
    require(
        normalization_roi.any(),
        f"{case_id}: whole_gland AND multimodal_valid está vacío.",
    )
    return normalization_roi, valid, lesion


# ============================================================
# VALIDACIÓN DE LA SALIDA NORMALIZADA
# ============================================================

def validate_normalized_hbv(
    case_id: str,
    original_hbv: sitk.Image,
    normalized_hbv: sitk.Image,
    normalization_roi: np.ndarray,
    application_mask: np.ndarray,
    expected_scale_method: str,
) -> dict[str, Any]:
    require(
        same_geometry(original_hbv, normalized_hbv),
        f"{case_id}: el pipeline HBV modificó la geometría.",
    )

    array = np.asarray(sitk.GetArrayFromImage(normalized_hbv), dtype=np.float64)
    require(np.isfinite(array).all(), f"{case_id}: la salida HBV contiene NaN o infinito.")
    require(
        np.all(array[~application_mask] == 0),
        f"{case_id}: existen valores HBV no cero fuera de multimodal_valid_mask.",
    )

    roi_values = array[normalization_roi]
    median = float(np.median(roi_values))
    scale, observed_scale_method = robust_scale(roi_values)

    require(
        np.isclose(median, 0.0, atol=1e-5),
        f"{case_id}: la mediana normalizada es {median}, no cero.",
    )
    require(
        np.isclose(scale, 1.0, atol=1e-5),
        f"{case_id}: la escala robusta normalizada es {scale}, no uno.",
    )
    require(
        observed_scale_method == expected_scale_method,
        f"{case_id}: el método robusto cambió después de normalizar.",
    )

    return {
        "normalized_roi_median": median,
        "normalized_roi_robust_scale": scale,
        "normalized_scale_validation_method": observed_scale_method,
        "normalized_all_finite": True,
        "outside_valid_zero": True,
        "exact_geometry_preserved": True,
    }


# ============================================================
# PIPELINE DWI-HBV
# ============================================================

def process_dwi_case(
    row: pd.Series,
    manifest: pd.DataFrame,
    project_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    case_id = str(row["case_id"])
    images = load_dwi_case(row, manifest, project_root)
    normalization_roi, application_mask, lesion = build_dwi_masks(case_id, images)

    # HBV no recibe N4. El primer cambio de intensidad es el clipping.
    clipped_hbv, clip_lower, clip_upper = clip_intensity(
        image=images["hbv"],
        normalization_roi=normalization_roi,
        application_mask=application_mask,
        lower_percentile=LOWER_PERCENTILE,
        upper_percentile=UPPER_PERCENTILE,
    )

    (
        normalized_hbv,
        normalization_center,
        normalization_mad,
        normalization_scale,
        normalization_scale_method,
    ) = robust_zscore(
        image=clipped_hbv,
        normalization_roi=normalization_roi,
        application_mask=application_mask,
    )

    validation = validate_normalized_hbv(
        case_id=case_id,
        original_hbv=images["hbv"],
        normalized_hbv=normalized_hbv,
        normalization_roi=normalization_roi,
        application_mask=application_mask,
        expected_scale_method=normalization_scale_method,
    )

    save_image(
        clipped_hbv,
        output_dir / "hbv_clipped" / f"{case_id}_hbv_clipped.nii.gz",
    )
    save_image(
        normalized_hbv,
        output_dir / "hbv_normalized" / f"{case_id}_hbv_normalized.nii.gz",
    )

    return {
        "case_id": case_id,
        "normalization_roi_voxel_count": int(normalization_roi.sum()),
        "multimodal_valid_voxel_count": int(application_mask.sum()),
        "lesion_voxel_count": int(lesion.sum()),
        "lesion_valid_fraction": float(np.mean(application_mask[lesion])),
        "n4_applied": False,
        "b_value_status": "not_inferred_by_test",
        "clip_lower": float(clip_lower),
        "clip_upper": float(clip_upper),
        "normalization_center": float(normalization_center),
        "normalization_mad": float(normalization_mad),
        "normalization_scale": float(normalization_scale),
        "normalization_scale_method": normalization_scale_method,
        **validation,
    }


# ============================================================
# MAIN
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--patients",
        type=int,
        default=N_PATIENTS,
        help="Número reproducible de casos; 0 procesa todo el manifest.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = resolve_path(project_root, args.manifest)
    output_dir = resolve_path(project_root, args.output_dir)

    manifest, selected = select_test_cases(
        manifest_path=manifest_path,
        patient_count=args.patients,
        random_seed=args.seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("TEST DWI-HBV — FASE 4")
    print("=" * 60)
    print(f"Casos seleccionados: {len(selected)}")

    results: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(selected.iterrows(), start=1):
        case_id = str(row["case_id"])
        print(f"\n[{position}/{len(selected)}] Procesando {case_id}")

        metrics = process_dwi_case(
            row=row,
            manifest=manifest,
            project_root=project_root,
            output_dir=output_dir,
        )
        results.append(metrics)

        print(f"Clipping: P0.5={metrics['clip_lower']:.8f}")
        print(f"          P99.5={metrics['clip_upper']:.8f}")
        print(f"Mediana normalizada: {metrics['normalized_roi_median']:.8f}")
        print(f"Escala normalizada:  {metrics['normalized_roi_robust_scale']:.8f}")
        print("Estado del pipeline: PASS")

    metrics_df = pd.DataFrame(results)
    metrics_path = output_dir / "dwi_integration_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    summary = {
        "status": "PASS",
        "processed_cases": int(len(metrics_df)),
        "modality": "hbv",
        "n4_applied": False,
        "clip_percentiles": [LOWER_PERCENTILE, UPPER_PERCENTILE],
        "normalization": "robust_zscore",
        "b_value_inferred": False,
        "metrics_path": str(metrics_path),
    }
    summary_path = output_dir / "dwi_integration_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("TEST DWI-HBV FINALIZADO: PASS")
    print(f"Métricas: {metrics_path}")
    print(f"Resumen: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()

