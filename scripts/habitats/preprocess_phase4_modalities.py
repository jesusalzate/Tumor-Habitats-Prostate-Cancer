#!/usr/bin/env python3
"""Phase 4 modality-specific preprocessing in one compact HDF5 container."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from matplotlib.backends.backend_pdf import PdfPages


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase4_preprocessing_v1.yaml"
)
DEFAULT_CASE_MANIFEST = (
    PROJECT_ROOT
    / "artifacts"
    / "habitats"
    / "prostate_mri_habitats_v1"
    / "case_manifest.csv"
)
MODALITIES = ("t2w", "adc", "hbv")
REQUIRED_DATASETS = (
    "t2w",
    "adc",
    "hbv",
    "lesion_mask",
    "whole_gland_mask",
    "multimodal_valid_mask",
)
B_VALUE_COLUMNS = (
    "hbv_b_value",
    "high_b_value",
    "diffusion_b_value",
    "b_value",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def image_geometry(image: sitk.Image) -> dict[str, Any]:
    return {
        "size": tuple(int(value) for value in image.GetSize()),
        "spacing": tuple(float(value) for value in image.GetSpacing()),
        "origin": tuple(float(value) for value in image.GetOrigin()),
        "direction": tuple(float(value) for value in image.GetDirection()),
    }


def same_geometry(first: sitk.Image, second: sitk.Image, atol: float = 1e-6) -> bool:
    first_geometry = image_geometry(first)
    second_geometry = image_geometry(second)
    return (
        first_geometry["size"] == second_geometry["size"]
        and np.allclose(
            first_geometry["spacing"], second_geometry["spacing"], atol=atol, rtol=0
        )
        and np.allclose(
            first_geometry["origin"], second_geometry["origin"], atol=atol, rtol=0
        )
        and np.allclose(
            first_geometry["direction"],
            second_geometry["direction"],
            atol=atol,
            rtol=0,
        )
    )


def binary_array(image: sitk.Image) -> np.ndarray:
    return np.asarray(sitk.GetArrayFromImage(image)) > 0


def robust_location_scale(
    values: np.ndarray,
    minimum_scale: float = 1e-12,
) -> tuple[float, float, str]:
    values = np.asarray(values, dtype=np.float64)
    require(values.size > 0, "Cannot fit robust normalization on an empty ROI")
    require(np.isfinite(values).all(), "Normalization ROI contains non-finite values")

    center = float(np.median(values))
    mad_scale = float(1.4826 * np.median(np.abs(values - center)))
    if np.isfinite(mad_scale) and mad_scale > minimum_scale:
        return center, mad_scale, "1.4826_mad"

    q25, q75 = np.quantile(values, [0.25, 0.75])
    iqr_scale = float((q75 - q25) / 1.349)
    require(
        np.isfinite(iqr_scale) and iqr_scale > minimum_scale,
        "Both MAD and IQR robust scales are zero or non-finite",
    )
    return center, iqr_scale, "iqr_divided_by_1.349"


def robust_clip_and_normalize(
    array: np.ndarray,
    normalization_roi: np.ndarray,
    application_mask: np.ndarray,
    clip_percentiles: tuple[float, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    array = np.asarray(array, dtype=np.float32)
    normalization_roi = np.asarray(normalization_roi, dtype=bool)
    application_mask = np.asarray(application_mask, dtype=bool)

    require(array.shape == normalization_roi.shape, "ROI and image shapes differ")
    require(array.shape == application_mask.shape, "Validity mask and image shapes differ")
    require(normalization_roi.any(), "Normalization ROI is empty")
    require(
        np.isfinite(array[application_mask]).all(),
        "Application region contains non-finite values",
    )

    roi_values = np.asarray(array[normalization_roi], dtype=np.float64)
    low, high = np.percentile(roi_values, clip_percentiles)
    require(np.isfinite(low) and np.isfinite(high), "Clipping limits are non-finite")
    require(high > low, "Clipping limits have zero robust range")

    clipped_roi = np.clip(roi_values, low, high)
    center, scale, scale_method = robust_location_scale(clipped_roi)

    output = np.zeros(array.shape, dtype=np.float32)
    valid_values = np.clip(
        np.asarray(array[application_mask], dtype=np.float64), low, high
    )
    output[application_mask] = ((valid_values - center) / scale).astype(np.float32)

    normalized_roi = np.asarray(output[normalization_roi], dtype=np.float64)
    normalized_center, normalized_scale, normalized_scale_method = (
        robust_location_scale(normalized_roi)
    )
    require(
        normalized_scale_method == scale_method,
        "Robust scale fallback changed after normalization",
    )

    statistics = {
        "raw_roi_voxel_count": int(roi_values.size),
        "raw_roi_min": float(np.min(roi_values)),
        "raw_roi_p005": float(np.percentile(roi_values, 0.5)),
        "raw_roi_p50": float(np.median(roi_values)),
        "raw_roi_p995": float(np.percentile(roi_values, 99.5)),
        "raw_roi_max": float(np.max(roi_values)),
        "raw_roi_nonpositive_fraction": float(np.mean(roi_values <= 0)),
        "clip_lower": float(low),
        "clip_upper": float(high),
        "clip_below_fraction": float(np.mean(roi_values < low)),
        "clip_above_fraction": float(np.mean(roi_values > high)),
        "normalization_center": center,
        "normalization_scale": scale,
        "normalization_scale_method": scale_method,
        "normalized_roi_median": float(normalized_center),
        "normalized_roi_robust_scale": float(normalized_scale),
        "normalized_roi_min": float(np.min(normalized_roi)),
        "normalized_roi_max": float(np.max(normalized_roi)),
        "normalized_application_finite": bool(
            np.isfinite(output[application_mask]).all()
        ),
    }
    return output, statistics


def n4_correct_t2w(
    image: sitk.Image,
    gland_mask: sitk.Image,
    settings: dict[str, Any],
) -> tuple[sitk.Image, dict[str, Any]]:
    require(same_geometry(image, gland_mask), "N4 image and gland mask geometry differ")

    image_float = sitk.Cast(image, sitk.sitkFloat32)
    mask_uint8 = sitk.Cast(gland_mask > 0, sitk.sitkUInt8)
    require(int(sitk.GetArrayViewFromImage(mask_uint8).sum()) > 0, "N4 mask is empty")

    shrink_factor = int(settings["n4_shrink_factor"])
    shrink = [shrink_factor] * image.GetDimension()
    if shrink_factor > 1:
        working_image = sitk.Shrink(image_float, shrink)
        working_mask = sitk.Shrink(mask_uint8, shrink)
    else:
        working_image = image_float
        working_mask = mask_uint8
    require(
        int(sitk.GetArrayViewFromImage(working_mask).sum()) > 0,
        "N4 mask became empty after shrinking",
    )

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(
        [int(value) for value in settings["n4_maximum_iterations"]]
    )
    corrector.SetConvergenceThreshold(float(settings["n4_convergence_threshold"]))
    corrector.Execute(working_image, working_mask)

    log_bias = corrector.GetLogBiasFieldAsImage(image_float)
    corrected = image_float / sitk.Exp(log_bias)

    gland = binary_array(mask_uint8)
    log_values = np.asarray(sitk.GetArrayFromImage(log_bias), dtype=np.float64)[gland]
    correction = np.exp(-log_values)
    metrics = {
        "n4_applied": True,
        "n4_shrink_factor": shrink_factor,
        "n4_elapsed_iterations": int(corrector.GetElapsedIterations()),
        "n4_convergence_measurement": float(
            corrector.GetCurrentConvergenceMeasurement()
        ),
        "n4_log_bias_p05": float(np.percentile(log_values, 5)),
        "n4_log_bias_p50": float(np.median(log_values)),
        "n4_log_bias_p95": float(np.percentile(log_values, 95)),
        "n4_correction_factor_p05": float(np.percentile(correction, 5)),
        "n4_correction_factor_p50": float(np.median(correction)),
        "n4_correction_factor_p95": float(np.percentile(correction, 95)),
    }
    require(same_geometry(image, corrected), "N4 changed T2W geometry")
    return corrected, metrics


def no_n4_metrics() -> dict[str, Any]:
    return {
        "n4_applied": False,
        "n4_shrink_factor": 0,
        "n4_elapsed_iterations": 0,
        "n4_convergence_measurement": np.nan,
        "n4_log_bias_p05": np.nan,
        "n4_log_bias_p50": np.nan,
        "n4_log_bias_p95": np.nan,
        "n4_correction_factor_p05": np.nan,
        "n4_correction_factor_p50": np.nan,
        "n4_correction_factor_p95": np.nan,
    }


def adc_plausibility(
    statistics: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[str, str]:
    limits = settings["numerical_plausibility"]
    failures: list[str] = []
    median = float(statistics["raw_roi_p50"])
    p995 = float(statistics["raw_roi_p995"])
    if not float(limits["roi_median_minimum"]) <= median <= float(
        limits["roi_median_maximum"]
    ):
        failures.append("roi_median_outside_broad_plausibility_range")
    if not float(limits["roi_p995_minimum"]) <= p995 <= float(
        limits["roi_p995_maximum"]
    ):
        failures.append("roi_p995_outside_broad_plausibility_range")
    if failures:
        return "warning", ";".join(failures)
    return "numerically_plausible_scanner_scaled_adc", ""


def read_phase3_case(row: pd.Series) -> dict[str, sitk.Image]:
    paths = {
        "t2w": row["output_t2w_path"],
        "adc": row["output_adc_path"],
        "hbv": row["output_hbv_path"],
        "lesion_mask": row["output_lesion_path"],
        "whole_gland_mask": row["output_gland_path"],
        "multimodal_valid_mask": row["output_valid_path"],
    }
    missing = [
        str(resolve_project_path(value))
        for value in paths.values()
        if not resolve_project_path(value).is_file()
    ]
    require(not missing, f"Missing phase 3 files: {missing}")
    return {
        name: sitk.ReadImage(str(resolve_project_path(path)))
        for name, path in paths.items()
    }


def b_value_for_case(manifest_row: pd.Series | None) -> tuple[float, str, str]:
    if manifest_row is None:
        return np.nan, "not_available", ""
    for column in B_VALUE_COLUMNS:
        if column in manifest_row.index and pd.notna(manifest_row[column]):
            return float(manifest_row[column]), "available", column
    return np.nan, "not_available_in_case_manifest", ""


def prefix_keys(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def write_case_group(
    cases_group: h5py.Group,
    row: pd.Series,
    images: dict[str, sitk.Image],
    arrays: dict[str, np.ndarray],
    storage: dict[str, Any],
) -> None:
    case_id = str(row["case_id"])
    group = cases_group.create_group(case_id)
    group.attrs["case_id"] = case_id
    group.attrs["cohort_id"] = str(row["cohort_id"])
    group.attrs["patient_key"] = str(row["patient_key"])
    group.attrs["protocol_role"] = str(row["protocol_role"])
    group.attrs["split_role"] = str(row["split_role"])
    group.attrs["annotation_variant"] = str(row["annotation_variant"])
    group.attrs["array_order"] = "zyx"

    geometry = image_geometry(images["t2w"])
    group.attrs["size_xyz"] = geometry["size"]
    group.attrs["spacing_xyz_mm"] = geometry["spacing"]
    group.attrs["origin_xyz"] = geometry["origin"]
    group.attrs["direction_row_major"] = geometry["direction"]

    for name in REQUIRED_DATASETS:
        group.create_dataset(
            name,
            data=arrays[name],
            compression=str(storage["compression"]),
            shuffle=bool(storage["shuffle"]),
            chunks=True,
        )


def preprocess_case(
    row: pd.Series,
    manifest_row: pd.Series | None,
    config: dict[str, Any],
    cases_group: h5py.Group,
    skip_n4: bool,
) -> dict[str, Any]:
    started = time.perf_counter()
    images = read_phase3_case(row)
    reference = images["t2w"]
    require(
        all(same_geometry(reference, image) for image in images.values()),
        f"{row['case_id']}: phase 3 inputs do not share exact geometry",
    )

    lesion = binary_array(images["lesion_mask"])
    gland = binary_array(images["whole_gland_mask"])
    valid = binary_array(images["multimodal_valid_mask"])
    require(lesion.any(), f"{row['case_id']}: lesion mask is empty")
    require(gland.any(), f"{row['case_id']}: gland mask is empty")
    require(valid.any(), f"{row['case_id']}: multimodal valid mask is empty")

    normalization_roi = gland & valid
    require(
        normalization_roi.any(),
        f"{row['case_id']}: gland and multimodal-valid intersection is empty",
    )
    lesion_valid_fraction = float(np.mean(valid[lesion]))
    require(
        np.isclose(lesion_valid_fraction, 1.0),
        f"{row['case_id']}: lesion is not fully covered by multimodal valid mask",
    )

    t2w_settings = config["modalities"]["t2w"]
    if bool(t2w_settings["n4_bias_correction"]) and not skip_n4:
        t2w_for_normalization, n4_metrics = n4_correct_t2w(
            images["t2w"], images["whole_gland_mask"], t2w_settings
        )
    else:
        t2w_for_normalization = sitk.Cast(images["t2w"], sitk.sitkFloat32)
        n4_metrics = no_n4_metrics()

    source_images = {
        "t2w": t2w_for_normalization,
        "adc": sitk.Cast(images["adc"], sitk.sitkFloat32),
        "hbv": sitk.Cast(images["hbv"], sitk.sitkFloat32),
    }
    normalized_arrays: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {
        "case_id": str(row["case_id"]),
        "cohort_id": str(row["cohort_id"]),
        "patient_key": str(row["patient_key"]),
        "protocol_role": str(row["protocol_role"]),
        "split_role": str(row["split_role"]),
        "cv_fold": row["cv_fold"],
        "annotation_variant": str(row["annotation_variant"]),
        "phase3_registration_strategy": str(row["registration_strategy"]),
        "exact_geometry_preserved": True,
        "gland_voxel_count": int(gland.sum()),
        "normalization_roi_voxel_count": int(normalization_roi.sum()),
        "lesion_voxel_count": int(lesion.sum()),
        "lesion_valid_fraction": lesion_valid_fraction,
    }

    for modality in MODALITIES:
        modality_array = np.asarray(
            sitk.GetArrayFromImage(source_images[modality]), dtype=np.float32
        )
        normalized, modality_statistics = robust_clip_and_normalize(
            modality_array,
            normalization_roi,
            valid,
            tuple(float(value) for value in config["modalities"][modality]["clip_percentiles"]),
        )
        normalized_arrays[modality] = normalized
        metrics.update(prefix_keys(modality, modality_statistics))

    metrics.update(prefix_keys("t2w", n4_metrics))
    adc_status, adc_reasons = adc_plausibility(
        {
            key.removeprefix("adc_"): value
            for key, value in metrics.items()
            if key.startswith("adc_")
        },
        config["modalities"]["adc"],
    )
    metrics["adc_unit_status"] = adc_status
    metrics["adc_unit_warning_reasons"] = adc_reasons
    hbv_b_value, hbv_b_value_status, hbv_b_value_source = b_value_for_case(
        manifest_row
    )
    metrics["hbv_b_value"] = hbv_b_value
    metrics["hbv_b_value_status"] = hbv_b_value_status
    metrics["hbv_b_value_source"] = hbv_b_value_source

    arrays = {
        **normalized_arrays,
        "lesion_mask": lesion.astype(np.uint8),
        "whole_gland_mask": gland.astype(np.uint8),
        "multimodal_valid_mask": valid.astype(np.uint8),
    }
    write_case_group(
        cases_group,
        row,
        images,
        arrays,
        config["storage"],
    )
    metrics["runtime_seconds"] = float(time.perf_counter() - started)
    return metrics


def validate_input_scope(
    registration: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    inputs = config["inputs"]
    require(
        len(registration) == int(inputs["required_case_count"]),
        f"Expected {inputs['required_case_count']} phase 3 rows, found {len(registration)}",
    )
    require(registration["case_id"].is_unique, "Phase 3 case IDs are not unique")
    require(registration["success"].astype(bool).all(), "Phase 3 contains failures")
    require(
        registration["exact_geometry_all_outputs"].astype(bool).all(),
        "Phase 3 contains geometry mismatches",
    )
    require(
        np.allclose(
            registration["lesion_inside_multimodal_fov_fraction"].astype(float), 1.0
        ),
        "Phase 3 contains incomplete lesion coverage",
    )
    require(
        set(registration["registration_strategy"])
        == {config["protocol"]["required_phase3_strategy"]},
        "Phase 3 strategy is not the frozen physical identity resample-to-match",
    )
    observed_counts = registration.groupby("split_role").size().to_dict()
    expected_counts = {
        str(key): int(value)
        for key, value in inputs["required_split_counts"].items()
    }
    require(
        observed_counts == expected_counts,
        f"Unexpected split counts: {observed_counts}, expected {expected_counts}",
    )
    require(
        "locked_test" not in set(registration["split_role"]),
        "Locked test cases leaked into phase 4",
    )


def validate_outputs(
    h5_path: Path,
    metrics: pd.DataFrame,
    config: dict[str, Any],
    expected_case_ids: set[str],
) -> dict[str, Any]:
    qc = config["quality_control"]
    require(metrics["case_id"].is_unique, "Phase 4 metrics contain duplicate cases")
    require(set(metrics["case_id"]) == expected_case_ids, "Metrics case set mismatch")
    require(
        metrics["exact_geometry_preserved"].astype(bool).all(),
        "Phase 4 changed image geometry",
    )
    require(
        np.allclose(metrics["lesion_valid_fraction"].astype(float), 1.0),
        "Phase 4 contains incomplete lesion coverage",
    )
    for modality in MODALITIES:
        require(
            metrics[f"{modality}_normalized_application_finite"].astype(bool).all(),
            f"{modality}: non-finite normalized values",
        )
        require(
            (
                metrics[f"{modality}_normalized_roi_median"].astype(float).abs()
                <= float(qc["require_normalized_roi_median_absolute_maximum"])
            ).all(),
            f"{modality}: normalized ROI median is not zero",
        )
        require(
            np.allclose(
                metrics[f"{modality}_normalized_roi_robust_scale"].astype(float),
                1.0,
                atol=float(qc["require_normalized_roi_robust_scale_tolerance"]),
                rtol=0,
            ),
            f"{modality}: normalized robust scale is not one",
        )

    with h5py.File(h5_path, "r") as container:
        require(bool(container.attrs["complete"]), "HDF5 completion marker is false")
        cases = container["cases"]
        require(set(cases.keys()) == expected_case_ids, "HDF5 case set mismatch")
        for case_id in cases:
            require(
                set(cases[case_id].keys()) == set(REQUIRED_DATASETS),
                f"{case_id}: HDF5 datasets mismatch",
            )
            shapes = {
                tuple(cases[case_id][dataset].shape) for dataset in REQUIRED_DATASETS
            }
            require(len(shapes) == 1, f"{case_id}: HDF5 array shapes differ")

    adc_warning_count = int(metrics["adc_unit_status"].eq("warning").sum())
    missing_b_value_count = int(
        (~metrics["hbv_b_value_status"].eq("available")).sum()
    )
    return {
        "status": "PASS",
        "case_count": int(len(metrics)),
        "development_case_count": int(metrics["split_role"].eq("development").sum()),
        "external_technical_case_count": int(
            metrics["split_role"].eq("external_technical").sum()
        ),
        "adc_numerical_plausibility_warning_count": adc_warning_count,
        "hbv_missing_b_value_count": missing_b_value_count,
        "all_geometry_preserved": True,
        "all_lesions_fully_valid": True,
        "all_normalized_arrays_finite": True,
        "all_normalized_roi_medians_zero": True,
        "all_normalized_roi_robust_scales_one": True,
    }


def choose_qc_cases(metrics: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    settings = config["quality_control"]["qc_sample"]
    selected = list(settings.get("always_include", []))
    seed = int(config["execution"]["random_seed"])
    development_n = int(settings["development_per_annotation_variant"])
    development = metrics.loc[metrics["split_role"].eq("development")]
    for index, (_, group) in enumerate(
        development.groupby("annotation_variant", sort=True)
    ):
        count = min(development_n, len(group))
        sampled = group.sample(n=count, random_state=seed + index)["case_id"].tolist()
        selected.extend(sampled)
    external = metrics.loc[metrics["split_role"].eq("external_technical")]
    external_n = min(int(settings["external_technical"]), len(external))
    if external_n:
        selected.extend(
            external.sample(n=external_n, random_state=seed)["case_id"].tolist()
        )
    available = set(metrics["case_id"])
    return list(dict.fromkeys(case_id for case_id in selected if case_id in available))


def display_limits(array: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    values = np.asarray(array, dtype=float)[mask & np.isfinite(array)]
    if values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(values, [1, 99])
    if high <= low:
        high = low + 1.0
    return float(low), float(high)


def draw_contours(
    axis: plt.Axes,
    gland_slice: np.ndarray,
    lesion_slice: np.ndarray,
) -> None:
    if gland_slice.any():
        axis.contour(gland_slice.astype(float), [0.5], colors=["lime"], linewidths=0.6)
    if lesion_slice.any():
        axis.contour(lesion_slice.astype(float), [0.5], colors=["red"], linewidths=1.0)


def render_qc_pdf(
    path: Path,
    h5_path: Path,
    registration: pd.DataFrame,
    selected_case_ids: list[str],
    protocol_id: str,
) -> None:
    row_map = registration.set_index("case_id")
    with PdfPages(path) as pdf, h5py.File(h5_path, "r") as container:
        for case_id in selected_case_ids:
            row = row_map.loc[case_id]
            images = read_phase3_case(row)
            group = container["cases"][case_id]
            gland = np.asarray(group["whole_gland_mask"], dtype=bool)
            lesion = np.asarray(group["lesion_mask"], dtype=bool)
            lesion_per_slice = lesion.sum(axis=(1, 2))
            z = int(np.argmax(lesion_per_slice))
            gland_slice = gland[z]
            lesion_slice = lesion[z]

            figure, axes = plt.subplots(3, 3, figsize=(11, 10))
            for modality_index, modality in enumerate(MODALITIES):
                raw = np.asarray(
                    sitk.GetArrayFromImage(images[modality]), dtype=np.float32
                )
                normalized = np.asarray(group[modality], dtype=np.float32)
                low, high = display_limits(raw, gland)

                axes[modality_index, 0].imshow(
                    raw[z], cmap="gray", origin="lower", vmin=low, vmax=high
                )
                draw_contours(
                    axes[modality_index, 0], gland_slice, lesion_slice
                )
                axes[modality_index, 0].set_title(f"{modality.upper()} · antes")

                axes[modality_index, 1].imshow(
                    normalized[z],
                    cmap="gray",
                    origin="lower",
                    vmin=-3,
                    vmax=3,
                )
                draw_contours(
                    axes[modality_index, 1], gland_slice, lesion_slice
                )
                axes[modality_index, 1].set_title(f"{modality.upper()} · normalizada")

                axes[modality_index, 2].hist(
                    normalized[gland & np.asarray(group["multimodal_valid_mask"], bool)],
                    bins=80,
                    range=(-5, 5),
                    color="steelblue",
                )
                axes[modality_index, 2].axvline(0, color="black", linewidth=0.8)
                axes[modality_index, 2].set_title(
                    f"{modality.upper()} · próstata válida"
                )
                for column in (0, 1):
                    axes[modality_index, column].axis("off")

            figure.suptitle(
                f"{protocol_id}\n{case_id} · z={z} · verde=próstata · rojo=lesión",
                fontsize=12,
            )
            figure.tight_layout(rect=(0, 0, 1, 0.95))
            pdf.savefig(figure, dpi=140)
            plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument(
        "--skip-n4",
        action="store_true",
        help="Diagnostic-only non-conformant run; never use for production.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(
        int(config["execution"]["simpleitk_threads"])
    )

    registration_path = resolve_project_path(config["inputs"]["registration_metrics"])
    registration = pd.read_csv(registration_path)
    validate_input_scope(registration, config)

    case_manifest = pd.read_csv(DEFAULT_CASE_MANIFEST)
    manifest_map = {
        str(row.case_id): row
        for _, row in case_manifest.loc[
            case_manifest["case_id"].isin(registration["case_id"])
        ].iterrows()
    }

    selected = registration.sort_values("case_id").reset_index(drop=True)
    if args.case_id:
        requested = set(args.case_id)
        missing = requested - set(selected["case_id"])
        require(not missing, f"Unknown case IDs requested: {sorted(missing)}")
        selected = selected.loc[selected["case_id"].isin(requested)]
    if args.max_cases is not None:
        require(args.max_cases > 0, "--max-cases must be positive")
        selected = selected.head(args.max_cases)
    require(len(selected) > 0, "No cases selected")

    full_scope = len(selected) == len(registration) and not args.case_id
    run_scope = "full" if full_scope else "subset"
    output_directory = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_project_path(config["storage"]["output_directory"])
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    target_paths = {
        "container": output_directory / config["storage"]["container"],
        "metrics": output_directory / config["storage"]["metrics"],
        "summary": output_directory / config["storage"]["summary"],
        "qc_report": output_directory / config["storage"]["qc_report"],
    }
    active_targets = [
        path
        for name, path in target_paths.items()
        if name != "qc_report" or not args.skip_pdf
    ]
    existing = [str(path) for path in active_targets if path.exists()]
    require(
        args.overwrite or not existing,
        f"Outputs already exist; pass --overwrite to replace them: {existing}",
    )

    temporary_directory = Path(
        tempfile.mkdtemp(prefix=".phase4_", dir=output_directory)
    )
    temporary_paths = {
        name: temporary_directory / path.name for name, path in target_paths.items()
    }
    started = time.perf_counter()
    metric_rows: list[dict[str, Any]] = []
    try:
        with h5py.File(temporary_paths["container"], "w", track_order=True) as container:
            container.attrs["protocol_id"] = config["protocol"]["id"]
            container.attrs["parent_protocol"] = config["protocol"]["parent_protocol"]
            container.attrs["config_sha256"] = sha256_file(config_path)
            container.attrs["phase3_metrics_sha256"] = sha256_file(registration_path)
            container.attrs["phase3_registration_strategy"] = config["protocol"][
                "required_phase3_strategy"
            ]
            container.attrs["array_order"] = "zyx"
            container.attrs["run_scope"] = run_scope
            container.attrs["n4_skipped_diagnostic"] = bool(args.skip_n4)
            container.attrs["complete"] = False
            cases_group = container.create_group("cases", track_order=True)

            for index, (_, row) in enumerate(selected.iterrows(), start=1):
                case_id = str(row["case_id"])
                metrics = preprocess_case(
                    row,
                    manifest_map.get(case_id),
                    config,
                    cases_group,
                    args.skip_n4,
                )
                metric_rows.append(metrics)
                print(
                    f"[{index:03d}/{len(selected):03d}] {case_id} "
                    f"{metrics['runtime_seconds']:.1f}s",
                    flush=True,
                )
            container.attrs["case_count"] = len(selected)
            container.attrs["complete"] = True
            container.flush()

        metrics_frame = pd.DataFrame(metric_rows).sort_values("case_id")
        metrics_frame.to_csv(temporary_paths["metrics"], index=False)
        validation = validate_outputs(
            temporary_paths["container"],
            metrics_frame,
            config,
            set(selected["case_id"]),
        )
        validation["status"] = "PASS" if full_scope else "PASS_SUBSET"
        validation["run_scope"] = run_scope
        validation["n4_skipped_diagnostic"] = bool(args.skip_n4)
        validation["protocol_id"] = config["protocol"]["id"]
        validation["config_sha256"] = sha256_file(config_path)
        validation["phase3_metrics_sha256"] = sha256_file(registration_path)
        validation["runtime_seconds"] = float(time.perf_counter() - started)
        validation["storage_design"] = "one_hdf5_container"
        validation["filesystem_output_count"] = 3 if args.skip_pdf else 4
        validation["hbv_b_value_policy"] = (
            "record_available_metadata; do not infer missing values"
        )

        if not args.skip_pdf:
            qc_cases = choose_qc_cases(metrics_frame, config)
            render_qc_pdf(
                temporary_paths["qc_report"],
                temporary_paths["container"],
                selected,
                qc_cases,
                config["protocol"]["id"],
            )
            validation["qc_case_ids"] = qc_cases
            validation["qc_page_count"] = len(qc_cases)

        temporary_paths["summary"].write_text(
            json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for name, target in target_paths.items():
            if name == "qc_report" and args.skip_pdf:
                continue
            os.replace(temporary_paths[name], target)
        print(json.dumps(validation, indent=2, sort_keys=True), flush=True)
    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


if __name__ == "__main__":
    main()
