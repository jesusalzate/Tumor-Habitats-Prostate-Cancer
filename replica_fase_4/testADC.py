#!/usr/bin/env python3
"""Test independiente del pipeline ADC de la fase 4.

Este archivo no reemplaza el test de T2W. Ejecuta únicamente:

1. Validación geométrica de ADC y máscaras.
2. ROI = whole_gland_mask AND multimodal_valid_mask.
3. Control numérico no excluyente sobre el ADC original.
4. Clipping percentil 0.5–99.5.
5. Normalización mediante z-score robusto.
6. Validación de la salida ADC normalizada.

Un warning de plausibilidad ADC se registra, pero no elimina el caso ni detiene
el pipeline. Los errores de integridad sí detienen la ejecución.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml

from preprocess.adc_control import adc_numerical_control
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
CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "habitats"
    / "phase4_preprocessing_v1.yaml"
)
OUTPUT_DIR = SCRIPT_DIR / "tmp_test_adc"

RANDOM_SEED = 42
N_PATIENTS = 10
LOWER_PERCENTILE = 0.5
UPPER_PERCENTILE = 99.5

PATH_COLUMN_ALIASES = {
    "adc": ("adc_path", "output_adc_path"),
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


def load_adc_settings(config_path: Path) -> dict[str, Any]:
    """Carga los límites ADC reales; no inventa ni infiere unidades."""

    if not config_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el YAML de fase 4: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    require(isinstance(config, dict), "El YAML de fase 4 no es válido.")
    try:
        adc_settings = config["modalities"]["adc"]
    except (KeyError, TypeError) as exc:
        raise ValueError("El YAML no contiene modalities.adc.") from exc

    require(
        "numerical_plausibility" in adc_settings,
        "El YAML no contiene modalities.adc.numerical_plausibility.",
    )
    return adc_settings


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
# CARGA Y VALIDACIÓN DE ENTRADAS ADC
# ============================================================

def load_adc_case(
    row: pd.Series,
    manifest: pd.DataFrame,
    project_root: Path,
) -> dict[str, sitk.Image]:
    images = {
        name: read_image(project_root, row[find_path_column(manifest, name)])
        for name in PATH_COLUMN_ALIASES
    }

    adc = images["adc"]
    require(
        all(same_geometry(adc, image) for image in images.values()),
        f"{row['case_id']}: ADC y las máscaras no comparten geometría exacta.",
    )
    return images


def build_adc_masks(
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
        same_geometry(images["adc"], roi_image),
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

def validate_normalized_adc(
    case_id: str,
    original_adc: sitk.Image,
    normalized_adc: sitk.Image,
    normalization_roi: np.ndarray,
    application_mask: np.ndarray,
    expected_scale_method: str,
) -> dict[str, Any]:
    require(
        same_geometry(original_adc, normalized_adc),
        f"{case_id}: el pipeline ADC modificó la geometría.",
    )

    array = np.asarray(sitk.GetArrayFromImage(normalized_adc), dtype=np.float64)
    require(np.isfinite(array).all(), f"{case_id}: la salida ADC contiene NaN o infinito.")
    require(
        np.all(array[~application_mask] == 0),
        f"{case_id}: existen valores ADC no cero fuera de multimodal_valid_mask.",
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
# PIPELINE ADC
# ============================================================

def process_adc_case(
    row: pd.Series,
    manifest: pd.DataFrame,
    project_root: Path,
    output_dir: Path,
    adc_settings: dict[str, Any],
) -> dict[str, Any]:
    case_id = str(row["case_id"])
    images = load_adc_case(row, manifest, project_root)
    normalization_roi, application_mask, lesion = build_adc_masks(case_id, images)

    # El control usa ADC original. Debe ejecutarse antes de cualquier transformación.
    numerical_control = adc_numerical_control(
        image=images["adc"],
        normalization_roi=normalization_roi,
        settings=adc_settings,
    )

    clipped_adc, clip_lower, clip_upper = clip_intensity(
        image=images["adc"],
        normalization_roi=normalization_roi,
        application_mask=application_mask,
        lower_percentile=LOWER_PERCENTILE,
        upper_percentile=UPPER_PERCENTILE,
    )

    (
        normalized_adc,
        normalization_center,
        normalization_mad,
        normalization_scale,
        normalization_scale_method,
    ) = robust_zscore(
        image=clipped_adc,
        normalization_roi=normalization_roi,
        application_mask=application_mask,
    )

    validation = validate_normalized_adc(
        case_id=case_id,
        original_adc=images["adc"],
        normalized_adc=normalized_adc,
        normalization_roi=normalization_roi,
        application_mask=application_mask,
        expected_scale_method=normalization_scale_method,
    )

    save_image(
        clipped_adc,
        output_dir / "adc_clipped" / f"{case_id}_adc_clipped.nii.gz",
    )
    save_image(
        normalized_adc,
        output_dir / "adc_normalized" / f"{case_id}_adc_normalized.nii.gz",
    )

    return {
        "case_id": case_id,
        "normalization_roi_voxel_count": int(normalization_roi.sum()),
        "multimodal_valid_voxel_count": int(application_mask.sum()),
        "lesion_voxel_count": int(lesion.sum()),
        "lesion_valid_fraction": float(np.mean(application_mask[lesion])),
        **numerical_control,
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
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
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
    config_path = resolve_path(project_root, args.config)
    output_dir = resolve_path(project_root, args.output_dir)

    manifest, selected = select_test_cases(
        manifest_path=manifest_path,
        patient_count=args.patients,
        random_seed=args.seed,
    )
    adc_settings = load_adc_settings(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("TEST ADC — FASE 4")
    print("=" * 60)
    print(f"Casos seleccionados: {len(selected)}")

    results: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(selected.iterrows(), start=1):
        case_id = str(row["case_id"])
        print(f"\n[{position}/{len(selected)}] Procesando {case_id}")

        metrics = process_adc_case(
            row=row,
            manifest=manifest,
            project_root=project_root,
            output_dir=output_dir,
            adc_settings=adc_settings,
        )
        results.append(metrics)

        print(f"Control numérico: {metrics['adc_unit_status']}")
        if metrics["adc_unit_warning_reasons"]:
            print(f"Razones: {metrics['adc_unit_warning_reasons']}")
        print(f"Mediana normalizada: {metrics['normalized_roi_median']:.8f}")
        print(f"Escala normalizada:  {metrics['normalized_roi_robust_scale']:.8f}")
        print("Estado del pipeline: PASS")

    metrics_df = pd.DataFrame(results)
    metrics_path = output_dir / "adc_integration_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    warning_rows = metrics_df[metrics_df["adc_unit_status"] == "warning"]
    summary = {
        "status": "PASS",
        "processed_cases": int(len(metrics_df)),
        "adc_warning_count": int(len(warning_rows)),
        "adc_warning_case_ids": warning_rows["case_id"].astype(str).tolist(),
        "warnings_are_non_excluding": True,
        "metrics_path": str(metrics_path),
    }
    summary_path = output_dir / "adc_integration_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("TEST ADC FINALIZADO: PASS")
    print(f"Warnings ADC no excluyentes: {len(warning_rows)}")
    print(f"Métricas: {metrics_path}")
    print(f"Resumen: {summary_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
