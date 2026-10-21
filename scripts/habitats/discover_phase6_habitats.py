#!/usr/bin/env python3
"""Qualify voxel features and discover global imaging habitats."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from scipy import ndimage
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

try:
    from .build_phase5_feature_panels import (
        MODALITIES,
        extract_local_radiomics,
        image_from_array_and_group,
        require,
        resolve_project_path,
        sha256_file,
    )
except ImportError:
    from build_phase5_feature_panels import (
        MODALITIES,
        extract_local_radiomics,
        image_from_array_and_group,
        require,
        resolve_project_path,
        sha256_file,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase6_habitat_discovery_v1.yaml"
)
PANEL_DATASETS = {
    "panel_a": "panel_a_features",
    "panel_b": "panel_b_features",
}
FORBIDDEN_NAMES = {
    "case_cspca",
    "case_isup",
    "lesion_isup",
    "aggressive_cspca",
    "high_grade_cspca",
}


def weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    require(valid.any(), "Weighted quantile has no valid observations")
    order = np.argsort(values[valid], kind="mergesort")
    sorted_values = values[valid][order]
    sorted_weights = weights[valid][order]
    cumulative = np.cumsum(sorted_weights) - 0.5 * sorted_weights
    cumulative /= sorted_weights.sum()
    return float(
        np.interp(
            float(quantile),
            cumulative,
            sorted_values,
            left=sorted_values[0],
            right=sorted_values[-1],
        )
    )


def weighted_column_quantiles(
    matrix: np.ndarray, weights: np.ndarray, quantile: float
) -> np.ndarray:
    return np.asarray(
        [
            weighted_quantile(matrix[:, index], weights, quantile)
            for index in range(matrix.shape[1])
        ],
        dtype=np.float64,
    )


def fit_weighted_robust_transform(
    matrix: np.ndarray,
    weights: np.ndarray,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    medians = weighted_column_quantiles(matrix, weights, 0.5)
    imputed = np.where(np.isfinite(matrix), matrix, medians[None, :])
    lower = weighted_column_quantiles(imputed, weights, 0.25)
    upper = weighted_column_quantiles(imputed, weights, 0.75)
    scale = upper - lower
    scale[np.abs(scale) <= float(tolerance)] = 1.0
    return medians, medians.copy(), scale


def apply_robust_transform(
    matrix: np.ndarray,
    imputation: np.ndarray,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    imputed = np.where(np.isfinite(matrix), matrix, imputation[None, :])
    transformed = (imputed - center[None, :]) / scale[None, :]
    require(np.isfinite(transformed).all(), "Non-finite robust-scaled matrix")
    return transformed


def weighted_correlation(
    first: np.ndarray, second: np.ndarray, weights: np.ndarray
) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    first_centered = first - np.sum(weights * first)
    second_centered = second - np.sum(weights * second)
    covariance = np.sum(weights * first_centered * second_centered)
    variance_first = np.sum(weights * first_centered**2)
    variance_second = np.sum(weights * second_centered**2)
    denominator = np.sqrt(variance_first * variance_second)
    return 0.0 if denominator <= 0 else float(covariance / denominator)


def weighted_spearman_matrix(
    matrix: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    ranked = np.column_stack(
        [rankdata(matrix[:, index], method="average") for index in range(matrix.shape[1])]
    ).astype(np.float64)
    output = np.eye(matrix.shape[1], dtype=np.float64)
    for first in range(matrix.shape[1]):
        for second in range(first + 1, matrix.shape[1]):
            value = weighted_correlation(
                ranked[:, first], ranked[:, second], weights
            )
            output[first, second] = value
            output[second, first] = value
    return output


def icc_absolute_agreement_single(values: np.ndarray) -> float:
    """ICC(A,1), two-way random-effects absolute agreement."""
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and values.shape[1] >= 2, "ICC needs repeated measures")
    require(np.isfinite(values).all(), "ICC input must be complete")
    subjects, raters = values.shape
    require(subjects >= 2, "ICC needs at least two subjects")
    grand = float(values.mean())
    subject_means = values.mean(axis=1)
    rater_means = values.mean(axis=0)
    ms_subject = raters * np.sum((subject_means - grand) ** 2) / (subjects - 1)
    ms_rater = subjects * np.sum((rater_means - grand) ** 2) / (raters - 1)
    residual = values - subject_means[:, None] - rater_means[None, :] + grand
    ms_error = np.sum(residual**2) / ((subjects - 1) * (raters - 1))
    denominator = (
        ms_subject
        + (raters - 1) * ms_error
        + raters * (ms_rater - ms_error) / subjects
    )
    if denominator <= 0:
        return 1.0 if np.allclose(values, values[:, :1]) else float("nan")
    return float((ms_subject - ms_error) / denominator)


def fit_weighted_pca(
    matrix: np.ndarray,
    weights: np.ndarray,
    variance_retained: float,
    maximum_components: int,
) -> dict[str, np.ndarray | int | float]:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    mean = np.sum(matrix * weights[:, None], axis=0)
    centered = matrix - mean[None, :]
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    total = float(eigenvalues.sum())
    require(total > 0, "PCA covariance has zero total variance")
    ratios = eigenvalues / total
    components = int(np.searchsorted(np.cumsum(ratios), variance_retained) + 1)
    components = min(components, int(maximum_components), matrix.shape[1])
    return {
        "mean": mean,
        "components": eigenvectors[:, :components].T,
        "explained_variance": eigenvalues[:components],
        "explained_variance_ratio": ratios[:components],
        "retained_variance": float(ratios[:components].sum()),
        "component_count": components,
    }


def transform_pca(
    matrix: np.ndarray, pca: dict[str, np.ndarray | int | float] | None
) -> np.ndarray:
    if pca is None:
        return matrix
    return (
        matrix - np.asarray(pca["mean"], dtype=np.float64)[None, :]
    ) @ np.asarray(pca["components"], dtype=np.float64).T


def inverse_centroids(
    centroids: np.ndarray,
    pca: dict[str, np.ndarray | int | float] | None,
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    scaled = np.asarray(centroids, dtype=np.float64)
    if pca is not None:
        scaled = (
            scaled @ np.asarray(pca["components"], dtype=np.float64)
            + np.asarray(pca["mean"], dtype=np.float64)[None, :]
        )
    return scaled * scale[None, :] + center[None, :]


def canonical_order(
    original_centroids: np.ndarray, feature_names: list[str]
) -> np.ndarray:
    adc = original_centroids[:, feature_names.index("adc_intensity")]
    hbv = original_centroids[:, feature_names.index("hbv_intensity")]
    t2w = original_centroids[:, feature_names.index("t2w_intensity")]
    return np.lexsort((t2w, -hbv, adc)).astype(np.int32)


def nearest_centroid_labels(
    matrix: np.ndarray, centroids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    distances = ((matrix[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(distances, axis=1).astype(np.int16)
    return labels, np.sqrt(distances[np.arange(len(matrix)), labels])


def patient_lesion_weights(
    patient_keys: np.ndarray, lesion_keys: np.ndarray
) -> np.ndarray:
    patients = np.asarray(patient_keys).astype(str)
    lesions = np.asarray(lesion_keys).astype(str)
    output = np.zeros(len(patients), dtype=np.float64)
    unique_patients = np.unique(patients)
    for patient in unique_patients:
        patient_mask = patients == patient
        patient_lesions = np.unique(lesions[patient_mask])
        for lesion in patient_lesions:
            lesion_mask = patient_mask & (lesions == lesion)
            output[lesion_mask] = 1.0 / (
                len(unique_patients)
                * len(patient_lesions)
                * int(lesion_mask.sum())
            )
    output *= len(output) / output.sum()
    return output


def deterministic_indices(
    row_count: int, maximum: int, seed: int, key: str
) -> np.ndarray:
    if row_count <= maximum:
        return np.arange(row_count, dtype=np.int64)
    lesion_seed = int(seed) ^ int(zlib.crc32(key.encode("utf-8")))
    rng = np.random.default_rng(lesion_seed)
    return np.sort(rng.choice(row_count, size=maximum, replace=False))


def load_fit_exclusions(config: dict[str, Any]) -> frozenset[str]:
    """Case ids removed from the fit, e.g. failed visual registration review."""
    path = config["inputs"].get("fit_exclusion_csv")
    if not path:
        return frozenset()
    table = pd.read_csv(resolve_project_path(path))
    return frozenset(table["case_id"].astype(str))


def collect_sample(
    container_path: Path,
    panel: str,
    feature_names: list[str],
    split_role: str,
    maximum_voxels: int,
    seed: int,
    maximum_lesions: int | None = None,
    excluded_cases: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    arrays: list[np.ndarray] = []
    patients: list[str] = []
    lesions: list[str] = []
    variants: list[str] = []
    dataset_name = PANEL_DATASETS[panel]
    with h5py.File(container_path, "r") as container:
        full_names = json.loads(
            container.attrs[f"{panel}_feature_names_json"]
        )
        indices = [full_names.index(name) for name in feature_names]
        eligible: list[tuple[str, str]] = []
        for case_id, case_group in container["cases"].items():
            if str(case_group.attrs["split_role"]) != split_role:
                continue
            if str(case_id) in excluded_cases:
                continue
            for lesion_id, lesion_group in case_group["lesions"].items():
                if dataset_name in lesion_group:
                    eligible.append((str(case_id), str(lesion_id)))
        eligible.sort()
        if maximum_lesions is not None:
            eligible = eligible[: int(maximum_lesions)]
        for case_id, lesion_id in eligible:
            case_group = container["cases"][case_id]
            lesion_group = case_group["lesions"][lesion_id]
            matrix = np.asarray(lesion_group[dataset_name], dtype=np.float64)
            lesion_key = str(lesion_group.attrs["lesion_key"])
            selected = deterministic_indices(
                len(matrix), maximum_voxels, seed, lesion_key
            )
            arrays.append(matrix[selected][:, indices])
            patients.extend([str(case_group.attrs["patient_key"])] * len(selected))
            lesions.extend([lesion_key] * len(selected))
            variants.extend(
                [str(case_group.attrs["annotation_variant"])] * len(selected)
            )
    require(arrays, f"No {panel} lesions found for {split_role}")
    matrix = np.concatenate(arrays, axis=0)
    patient_array = np.asarray(patients, dtype=object)
    lesion_array = np.asarray(lesions, dtype=object)
    return {
        "matrix": matrix,
        "patient_keys": patient_array,
        "lesion_keys": lesion_array,
        "annotation_variants": np.asarray(variants, dtype=object),
        "weights": patient_lesion_weights(patient_array, lesion_array),
        "lesion_count": len(np.unique(lesion_array)),
        "patient_count": len(np.unique(patient_array)),
    }


def _baseline_rows_for_core(
    baseline_coordinates: np.ndarray,
    core_coordinates: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    baseline_linear = np.ravel_multi_index(baseline_coordinates.T, shape)
    core_linear = np.ravel_multi_index(core_coordinates.T, shape)
    order = np.argsort(baseline_linear)
    locations = np.searchsorted(baseline_linear[order], core_linear)
    require(
        np.all(locations < len(order)),
        "Core coordinates fall outside baseline lesion",
    )
    rows = order[locations]
    require(
        np.array_equal(baseline_linear[rows], core_linear),
        "Core coordinate lookup failed",
    )
    return rows


def stability_for_case(
    case_id: str,
    lesion_ids: list[str],
    phase4_path: str,
    phase5_path: str,
    phase5_config: dict[str, Any],
    structure_shape: tuple[int, int, int],
    sitk_threads: int,
) -> list[dict[str, Any]]:
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(sitk_threads))
    results: list[dict[str, Any]] = []
    with (
        h5py.File(phase4_path, "r") as phase4,
        h5py.File(phase5_path, "r") as phase5,
    ):
        phase4_group = phase4["cases"][case_id]
        phase5_case = phase5["cases"][case_id]
        images = {
            modality: image_from_array_and_group(
                np.asarray(phase4_group[modality]), phase4_group, sitk.sitkFloat32
            )
            for modality in MODALITIES
        }
        valid = np.asarray(
            phase4_group["multimodal_valid_mask"], dtype=bool
        )
        reference = images["t2w"]
        full_panel_names = json.loads(phase5.attrs["panel_b_feature_names_json"])
        radiomics_names = full_panel_names[3:]
        structure = np.ones(structure_shape, dtype=bool)
        for lesion_id in lesion_ids:
            lesion_group = phase5_case["lesions"][lesion_id]
            coordinates = np.asarray(lesion_group["index_zyx"], dtype=np.int32)
            baseline_panel = np.asarray(
                lesion_group["panel_b_features"], dtype=np.float64
            )
            mask = np.zeros(valid.shape, dtype=bool)
            mask[coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]] = True
            eroded = ndimage.binary_erosion(
                mask, structure=structure, border_value=0
            )
            dilated = (
                ndimage.binary_dilation(mask, structure=structure, border_value=0)
                & valid
            )
            core_coordinates = np.argwhere(eroded).astype(np.int32)
            require(
                len(core_coordinates) >= 2,
                f"{lesion_group.attrs['lesion_key']}: eroded core is too small",
            )
            baseline_rows = _baseline_rows_for_core(
                coordinates, core_coordinates, valid.shape
            )
            summaries = [
                np.nanmedian(baseline_panel[baseline_rows, 3:], axis=0)
            ]
            for perturbed in (eroded, dilated):
                perturbed_image = sitk.GetImageFromArray(
                    perturbed.astype(np.uint8)
                )
                perturbed_image.CopyInformation(reference)
                radiomics, names = extract_local_radiomics(
                    images,
                    perturbed_image,
                    core_coordinates,
                    phase5_config["panels"]["panel_b"],
                )
                require(names == radiomics_names, "Perturbed feature order changed")
                summaries.append(np.nanmedian(radiomics, axis=0))
            results.append(
                {
                    "case_id": case_id,
                    "lesion_id": lesion_id,
                    "lesion_key": str(lesion_group.attrs["lesion_key"]),
                    "values": np.vstack(summaries).astype(np.float32),
                    "core_voxel_count": int(len(core_coordinates)),
                }
            )
    return results


def compute_stability(
    phase4_path: Path,
    phase5_path: Path,
    phase5_config: dict[str, Any],
    config: dict[str, Any],
    workers: int,
    maximum_cases: int | None,
    excluded_cases: frozenset[str] = frozenset(),
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    tasks: list[tuple[str, list[str]]] = []
    with h5py.File(phase5_path, "r") as phase5:
        panel_names = json.loads(phase5.attrs["panel_b_feature_names_json"])
        radiomics_names = panel_names[3:]
        for case_id, case_group in phase5["cases"].items():
            if str(case_group.attrs["split_role"]) != config["inputs"]["fit_split_role"]:
                continue
            if str(case_id) in excluded_cases:
                continue
            lesion_ids = [
                str(lesion_id)
                for lesion_id, lesion_group in case_group["lesions"].items()
                if "panel_b_features" in lesion_group
            ]
            if lesion_ids:
                tasks.append((str(case_id), sorted(lesion_ids)))
    tasks.sort()
    if maximum_cases is not None:
        tasks = tasks[: int(maximum_cases)]
    results: list[dict[str, Any]] = []
    structure = tuple(
        int(value) for value in config["stability"]["morphology_structure_zyx"]
    )
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {
            executor.submit(
                stability_for_case,
                case_id,
                lesion_ids,
                str(phase4_path),
                str(phase5_path),
                phase5_config,
                structure,
                int(config["execution"]["simpleitk_threads_per_worker"]),
            ): case_id
            for case_id, lesion_ids in tasks
        }
        for index, future in enumerate(as_completed(futures), start=1):
            case_id = futures[future]
            try:
                results.extend(future.result())
            except Exception as error:
                raise RuntimeError(f"{case_id}: stability extraction failed") from error
            if index % 25 == 0 or index == len(futures):
                print(
                    f"[stability {index:03d}/{len(futures):03d}] "
                    f"{len(results)} lesions",
                    flush=True,
                )
    results.sort(key=lambda item: item["lesion_key"])
    values = np.stack([item["values"] for item in results], axis=0)
    lesion_keys = [item["lesion_key"] for item in results]
    core_counts = np.asarray(
        [item["core_voxel_count"] for item in results], dtype=np.int32
    )
    minimum_complete = int(
        config["stability"]["minimum_complete_lesions_per_feature"]
    )
    icc = np.full(len(radiomics_names), np.nan, dtype=np.float64)
    complete_counts = np.zeros(len(radiomics_names), dtype=np.int32)
    for feature_index in range(len(radiomics_names)):
        feature_values = values[:, :, feature_index].astype(np.float64)
        complete = np.isfinite(feature_values).all(axis=1)
        complete_counts[feature_index] = int(complete.sum())
        if complete.sum() >= minimum_complete:
            icc[feature_index] = icc_absolute_agreement_single(
                feature_values[complete]
            )
    return radiomics_names, lesion_keys, values, core_counts, np.column_stack(
        [icc, complete_counts]
    )


def select_panel_b_features(
    full_names: list[str],
    stability_names: list[str],
    stability_statistics: np.ndarray,
    sample: dict[str, Any],
    config: dict[str, Any],
) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    minimum_icc = float(config["stability"]["minimum_icc"])
    maximum_invalid = float(
        config["feature_preprocessing"]["maximum_invalid_fraction"]
    )
    tolerance = float(
        config["feature_preprocessing"]["constant_weighted_iqr_tolerance"]
    )
    maximum_correlation = float(
        config["feature_preprocessing"]["redundancy"][
            "maximum_absolute_correlation"
        ]
    )
    icc_by_name = {
        name: float(stability_statistics[index, 0])
        for index, name in enumerate(stability_names)
    }
    complete_by_name = {
        name: int(stability_statistics[index, 1])
        for index, name in enumerate(stability_names)
    }
    matrix = np.asarray(sample["matrix"], dtype=np.float64)
    weights = np.asarray(sample["weights"], dtype=np.float64)
    invalid = np.mean(~np.isfinite(matrix), axis=0)
    medians = weighted_column_quantiles(matrix, weights, 0.5)
    imputed = np.where(np.isfinite(matrix), matrix, medians[None, :])
    lower = weighted_column_quantiles(imputed, weights, 0.25)
    upper = weighted_column_quantiles(imputed, weights, 0.75)
    iqr = upper - lower

    rows: list[dict[str, Any]] = []
    candidate_names: list[str] = []
    for index, name in enumerate(full_names):
        is_intensity = index < 3
        icc = 1.0 if is_intensity else icc_by_name.get(name, np.nan)
        stable = is_intensity or (np.isfinite(icc) and icc >= minimum_icc)
        valid = invalid[index] <= maximum_invalid
        nonconstant = abs(iqr[index]) > tolerance
        candidate = stable and valid and nonconstant
        if candidate:
            candidate_names.append(name)
        reason = ""
        if not stable:
            reason = "icc_below_threshold_or_unavailable"
        elif not valid:
            reason = "invalid_fraction_above_threshold"
        elif not nonconstant:
            reason = "weighted_iqr_near_zero"
        rows.append(
            {
                "panel": "panel_b",
                "feature_name": name,
                "feature_role": "intensity" if is_intensity else "local_radiomics",
                "icc_absolute_agreement": icc,
                "icc_complete_lesion_count": (
                    int(sample["lesion_count"])
                    if is_intensity
                    else complete_by_name.get(name, 0)
                ),
                "invalid_fraction_development_sample": float(invalid[index]),
                "weighted_iqr_development_sample": float(iqr[index]),
                "passes_stability": bool(stable),
                "passes_invalid_fraction": bool(valid),
                "passes_constant_filter": bool(nonconstant),
                "passes_redundancy": False,
                "selected_for_clustering": False,
                "selection_order": -1,
                "correlated_with": "",
                "absolute_weighted_spearman": np.nan,
                "exclusion_reason": reason,
            }
        )

    priority = sorted(
        candidate_names,
        key=lambda name: (
            0 if name in full_names[:3] else 1,
            0.0 if name in full_names[:3] else -icc_by_name.get(name, -np.inf),
            full_names.index(name),
        ),
    )
    candidate_indices = [full_names.index(name) for name in priority]
    correlation = weighted_spearman_matrix(
        imputed[:, candidate_indices], weights
    )
    kept_positions: list[int] = []
    for position, name in enumerate(priority):
        row = rows[full_names.index(name)]
        if name in full_names[:3]:
            kept_positions.append(position)
            row["passes_redundancy"] = True
            row["selected_for_clustering"] = True
            continue
        conflicts = [
            kept
            for kept in kept_positions
            if abs(correlation[position, kept]) > maximum_correlation
        ]
        if conflicts:
            strongest = max(
                conflicts, key=lambda kept: abs(correlation[position, kept])
            )
            row["correlated_with"] = priority[strongest]
            row["absolute_weighted_spearman"] = float(
                abs(correlation[position, strongest])
            )
            row["exclusion_reason"] = "redundant_weighted_spearman"
        else:
            kept_positions.append(position)
            row["passes_redundancy"] = True
            row["selected_for_clustering"] = True
    selected_names = [priority[position] for position in kept_positions]
    for selection_order, name in enumerate(selected_names):
        rows[full_names.index(name)]["selection_order"] = selection_order
    require(
        all(name in selected_names for name in full_names[:3]),
        "Panel B selection removed a Panel A intensity",
    )
    selected_correlation = correlation[
        np.ix_(kept_positions, kept_positions)
    ]
    return selected_names, pd.DataFrame(rows), selected_correlation


def panel_a_selection_rows(
    names: list[str], sample: dict[str, Any]
) -> pd.DataFrame:
    matrix = np.asarray(sample["matrix"], dtype=np.float64)
    weights = np.asarray(sample["weights"], dtype=np.float64)
    medians = weighted_column_quantiles(matrix, weights, 0.5)
    imputed = np.where(np.isfinite(matrix), matrix, medians[None, :])
    iqr = weighted_column_quantiles(imputed, weights, 0.75) - weighted_column_quantiles(
        imputed, weights, 0.25
    )
    return pd.DataFrame(
        [
            {
                "panel": "panel_a",
                "feature_name": name,
                "feature_role": "intensity",
                "icc_absolute_agreement": 1.0,
                "icc_complete_lesion_count": int(sample["lesion_count"]),
                "invalid_fraction_development_sample": float(
                    np.mean(~np.isfinite(matrix[:, index]))
                ),
                "weighted_iqr_development_sample": float(iqr[index]),
                "passes_stability": True,
                "passes_invalid_fraction": True,
                "passes_constant_filter": True,
                "passes_redundancy": True,
                "selected_for_clustering": True,
                "selection_order": index,
                "correlated_with": "",
                "absolute_weighted_spearman": np.nan,
                "exclusion_reason": "",
            }
            for index, name in enumerate(names)
        ]
    )


def prepare_panel(
    sample: dict[str, Any],
    selected_names: list[str],
    source_names: list[str],
    config: dict[str, Any],
    use_pca: bool,
) -> dict[str, Any]:
    indices = [source_names.index(name) for name in selected_names]
    raw = np.asarray(sample["matrix"], dtype=np.float64)[:, indices]
    tolerance = float(
        config["feature_preprocessing"]["constant_weighted_iqr_tolerance"]
    )
    imputation, center, scale = fit_weighted_robust_transform(
        raw, sample["weights"], tolerance
    )
    scaled = apply_robust_transform(raw, imputation, center, scale)
    pca = None
    if use_pca:
        settings = config["feature_preprocessing"]["panel_b"]
        pca = fit_weighted_pca(
            scaled,
            sample["weights"],
            float(settings["variance_retained"]),
            int(settings["maximum_components"]),
        )
    transformed = transform_pca(scaled, pca)
    require(np.isfinite(transformed).all(), "Training transform is non-finite")
    return {
        **sample,
        "raw_selected": raw,
        "matrix_transformed": transformed.astype(np.float64),
        "selected_feature_names": selected_names,
        "imputation": imputation,
        "center": center,
        "scale": scale,
        "pca": pca,
    }


def transform_external(
    sample: dict[str, Any],
    source_names: list[str],
    model: dict[str, Any],
) -> np.ndarray:
    indices = [
        source_names.index(name) for name in model["selected_feature_names"]
    ]
    raw = np.asarray(sample["matrix"], dtype=np.float64)[:, indices]
    scaled = apply_robust_transform(
        raw, model["imputation"], model["center"], model["scale"]
    )
    return transform_pca(scaled, model["pca"])


def balanced_evaluation_indices(
    weights: np.ndarray, maximum: int, seed: int
) -> np.ndarray:
    if len(weights) <= maximum:
        return np.arange(len(weights), dtype=np.int64)
    rng = np.random.default_rng(seed)
    probabilities = np.asarray(weights, dtype=np.float64)
    probabilities /= probabilities.sum()
    return np.sort(
        rng.choice(len(weights), size=int(maximum), replace=False, p=probabilities)
    )


def bootstrap_once(
    repetition: int,
    matrix: np.ndarray,
    weights: np.ndarray,
    patient_inverse: np.ndarray,
    patient_count: int,
    evaluation: np.ndarray,
    reference_labels: np.ndarray,
    reference_centroids: np.ndarray,
    config: dict[str, Any],
    seed: int,
) -> float:
    rng = np.random.default_rng(seed + repetition)
    sampled = rng.integers(0, patient_count, size=patient_count)
    multiplicity = np.bincount(sampled, minlength=patient_count).astype(np.float64)
    row_multiplicity = multiplicity[patient_inverse]
    included = row_multiplicity > 0
    bootstrap_weights = weights[included] * row_multiplicity[included]
    settings = config["clustering"]
    bootstrap = settings["bootstrap"]
    estimator = MiniBatchKMeans(
        n_clusters=len(reference_centroids),
        init=np.asarray(reference_centroids, dtype=np.float64),
        n_init=int(bootstrap["refit_n_init"]),
        batch_size=int(settings["batch_size"]),
        max_iter=int(bootstrap["refit_max_iter"]),
        reassignment_ratio=float(settings["reassignment_ratio"]),
        random_state=seed + repetition,
    )
    estimator.fit(matrix[included], sample_weight=bootstrap_weights)
    labels = estimator.predict(matrix[evaluation])
    return float(adjusted_rand_score(reference_labels, labels))


def fit_panel_candidates(
    panel: str,
    model: dict[str, Any],
    config: dict[str, Any],
    candidate_k: list[int],
    seeds: list[int],
    bootstrap_repetitions: int,
    workers: int,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]]]:
    matrix = np.asarray(model["matrix_transformed"], dtype=np.float64)
    weights = np.asarray(model["weights"], dtype=np.float64)
    maximum_evaluation = int(
        config["voxel_sampling"]["metric_evaluation_maximum_voxels"]
    )
    evaluation = balanced_evaluation_indices(
        weights, maximum_evaluation, int(config["execution"]["random_seed"])
    )
    settings = config["clustering"]
    fitted: dict[int, list[dict[str, Any]]] = {}
    for k in candidate_k:
        fitted[k] = []
        for seed in seeds:
            estimator = MiniBatchKMeans(
                n_clusters=int(k),
                n_init=int(settings["n_init"]),
                batch_size=int(settings["batch_size"]),
                max_iter=int(settings["max_iter"]),
                reassignment_ratio=float(settings["reassignment_ratio"]),
                random_state=int(seed),
            )
            estimator.fit(matrix, sample_weight=weights)
            labels = estimator.predict(matrix[evaluation])
            fitted[k].append(
                {
                    "seed": int(seed),
                    "estimator": estimator,
                    "evaluation_labels": labels,
                    "silhouette": float(
                        silhouette_score(matrix[evaluation], labels)
                    ),
                    "calinski_harabasz": float(
                        calinski_harabasz_score(matrix[evaluation], labels)
                    ),
                    "davies_bouldin": float(
                        davies_bouldin_score(matrix[evaluation], labels)
                    ),
                    "inertia": float(estimator.inertia_),
                }
            )
        print(f"[clustering] {panel} k={k} seeds={len(seeds)}", flush=True)

    unique_patients, patient_inverse = np.unique(
        np.asarray(model["patient_keys"]).astype(str), return_inverse=True
    )
    aggregates: list[dict[str, Any]] = []
    references: dict[int, dict[str, Any]] = {}
    bootstrap_seed = int(settings["bootstrap"]["random_seed"])
    for k in candidate_k:
        runs = fitted[k]
        seed_ari = [
            adjusted_rand_score(
                runs[first]["evaluation_labels"],
                runs[second]["evaluation_labels"],
            )
            for first in range(len(runs))
            for second in range(first + 1, len(runs))
        ]
        reference = min(runs, key=lambda item: item["inertia"])
        reference_estimator = reference["estimator"]
        reference_labels = reference["evaluation_labels"]
        if bootstrap_repetitions > 0:
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
                futures = [
                    executor.submit(
                        bootstrap_once,
                        repetition,
                        matrix,
                        weights,
                        patient_inverse,
                        len(unique_patients),
                        evaluation,
                        reference_labels,
                        reference_estimator.cluster_centers_,
                        config,
                        bootstrap_seed + int(k) * 10000,
                    )
                    for repetition in range(bootstrap_repetitions)
                ]
                bootstrap_values = np.asarray(
                    [future.result() for future in futures], dtype=np.float64
                )
        else:
            bootstrap_values = np.asarray([], dtype=np.float64)

        all_labels = reference_estimator.predict(matrix)
        prevalence = np.asarray(
            [
                weights[all_labels == cluster].sum() / weights.sum()
                for cluster in range(k)
            ],
            dtype=np.float64,
        )
        lesion_keys = np.asarray(model["lesion_keys"]).astype(str)
        unique_lesions = np.unique(lesion_keys)
        lesion_fraction = np.asarray(
            [
                np.mean(
                    [
                        np.any(all_labels[lesion_keys == lesion] == cluster)
                        for lesion in unique_lesions
                    ]
                )
                for cluster in range(k)
            ],
            dtype=np.float64,
        )
        gates = settings["k_selection"]["gates"]
        bootstrap_median = (
            float(np.median(bootstrap_values))
            if len(bootstrap_values)
            else float(np.median(seed_ari) if seed_ari else 1.0)
        )
        gate_bootstrap = bootstrap_median >= float(
            gates["median_bootstrap_adjusted_rand_index_minimum"]
        )
        gate_prevalence = float(prevalence.min()) >= float(
            gates["global_cluster_prevalence_minimum"]
        )
        gate_lesions = float(lesion_fraction.min()) >= float(
            gates["lesions_containing_cluster_fraction_minimum"]
        )
        aggregates.append(
            {
                "panel": panel,
                "k": int(k),
                "silhouette": float(
                    np.median([run["silhouette"] for run in runs])
                ),
                "calinski_harabasz": float(
                    np.median([run["calinski_harabasz"] for run in runs])
                ),
                "davies_bouldin": float(
                    np.median([run["davies_bouldin"] for run in runs])
                ),
                "seed_adjusted_rand_index_median": float(
                    np.median(seed_ari) if seed_ari else 1.0
                ),
                "bootstrap_adjusted_rand_index_median": bootstrap_median,
                "bootstrap_adjusted_rand_index_p05": float(
                    np.percentile(bootstrap_values, 5)
                    if len(bootstrap_values)
                    else bootstrap_median
                ),
                "minimum_cluster_prevalence": float(prevalence.min()),
                "minimum_lesion_presence_fraction": float(
                    lesion_fraction.min()
                ),
                "gate_bootstrap": bool(gate_bootstrap),
                "gate_cluster_prevalence": bool(gate_prevalence),
                "gate_lesion_presence": bool(gate_lesions),
                "all_acceptance_gates": bool(
                    gate_bootstrap and gate_prevalence and gate_lesions
                ),
                "reference_seed": int(reference["seed"]),
                "evaluation_voxel_count": int(len(evaluation)),
                "bootstrap_repetitions": int(bootstrap_repetitions),
            }
        )
        references[k] = {
            "estimator": reference_estimator,
            "prevalence": prevalence,
            "lesion_fraction": lesion_fraction,
            "bootstrap_values": bootstrap_values,
        }
        print(
            f"[bootstrap] {panel} k={k} median_ARI={bootstrap_median:.3f}",
            flush=True,
        )

    metrics = pd.DataFrame(aggregates)
    metrics["rank_silhouette"] = metrics["silhouette"].rank(
        ascending=False, method="average"
    )
    metrics["rank_calinski_harabasz"] = metrics["calinski_harabasz"].rank(
        ascending=False, method="average"
    )
    metrics["rank_davies_bouldin"] = metrics["davies_bouldin"].rank(
        ascending=True, method="average"
    )
    metrics["rank_bootstrap"] = metrics[
        "bootstrap_adjusted_rand_index_median"
    ].rank(ascending=False, method="average")
    metrics["mean_rank"] = metrics[
        [
            "rank_silhouette",
            "rank_calinski_harabasz",
            "rank_davies_bouldin",
            "rank_bootstrap",
        ]
    ].mean(axis=1)
    eligible = metrics.loc[metrics["all_acceptance_gates"]]
    selection_pool = eligible if len(eligible) else metrics
    selected_row = selection_pool.sort_values(["mean_rank", "k"]).iloc[0]
    selected_k = int(selected_row["k"])
    metrics["selected"] = metrics["k"].eq(selected_k)
    metrics["selection_passed_all_gates"] = bool(len(eligible))
    return metrics, references


def finalize_panel_model(
    model: dict[str, Any],
    metrics: pd.DataFrame,
    references: dict[int, dict[str, Any]],
    external: dict[str, Any],
    external_source_names: list[str],
) -> dict[str, Any]:
    selected = metrics.loc[metrics["selected"]].iloc[0]
    selected_k = int(selected["k"])
    reference = references[selected_k]
    transformed_centroids = np.asarray(
        reference["estimator"].cluster_centers_, dtype=np.float64
    )
    original = inverse_centroids(
        transformed_centroids,
        model["pca"],
        model["center"],
        model["scale"],
    )
    order = canonical_order(original, model["selected_feature_names"])
    transformed_centroids = transformed_centroids[order]
    original = original[order]
    development_labels, development_distances = nearest_centroid_labels(
        model["matrix_transformed"], transformed_centroids
    )
    development_prevalence = np.asarray(
        [
            model["weights"][development_labels == cluster].sum()
            / model["weights"].sum()
            for cluster in range(selected_k)
        ]
    )
    external_transformed = transform_external(
        external, external_source_names, model
    )
    external_labels, external_distances = nearest_centroid_labels(
        external_transformed, transformed_centroids
    )
    external_prevalence = np.asarray(
        [
            external["weights"][external_labels == cluster].sum()
            / external["weights"].sum()
            for cluster in range(selected_k)
        ]
    )
    return {
        **model,
        "selected_k": selected_k,
        "selected_seed": int(selected["reference_seed"]),
        "selection_passed_all_gates": bool(
            selected["selection_passed_all_gates"]
        ),
        "centroids_transformed": transformed_centroids,
        "centroids_original_features": original,
        "development_prevalence": development_prevalence,
        "development_distance_mean": float(development_distances.mean()),
        "external_prevalence": external_prevalence,
        "external_distance_mean": float(external_distances.mean()),
        "external_distance_p95": float(np.percentile(external_distances, 95)),
        "external_transformed_voxel_count": int(len(external_transformed)),
        "external_lesion_count": int(external["lesion_count"]),
        "external_patient_count": int(external["patient_count"]),
    }


def write_string_dataset(
    group: h5py.Group, name: str, values: list[str], compression: str | None = None
) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    options = {} if compression is None else {"compression": compression}
    group.create_dataset(name, data=np.asarray(values, dtype=dtype), **options)


def write_model_container(
    path: Path,
    config: dict[str, Any],
    config_sha256: str,
    phase5_sha256: str,
    stability_names: list[str],
    stability_lesions: list[str],
    stability_values: np.ndarray,
    stability_core_counts: np.ndarray,
    stability_statistics: np.ndarray,
    panel_models: dict[str, dict[str, Any]],
    full_scope: bool,
) -> None:
    compression = str(config["storage"]["compression"])
    with h5py.File(path, "w", track_order=True) as output:
        output.attrs["protocol_id"] = config["protocol"]["id"]
        output.attrs["parent_protocol"] = config["protocol"]["parent_protocol"]
        output.attrs["config_sha256"] = config_sha256
        output.attrs["phase5_container_sha256"] = phase5_sha256
        output.attrs["phase5_protocol_id"] = config["protocol"][
            "required_phase5_protocol"
        ]
        output.attrs["fit_scope"] = config["inputs"]["fit_split_role"]
        output.attrs["transfer_scope"] = config["inputs"]["transfer_split_role"]
        output.attrs["outcomes_used"] = False
        output.attrs["clinical_variables_used"] = False
        output.attrs["run_scope"] = "full" if full_scope else "subset"
        output.attrs["complete"] = False

        stability_group = output.create_group("stability", track_order=True)
        write_string_dataset(
            stability_group,
            "feature_names",
            stability_names,
            compression,
        )
        write_string_dataset(
            stability_group,
            "lesion_keys",
            stability_lesions,
            compression,
        )
        stability_group.create_dataset(
            "perturbed_lesion_medians",
            data=stability_values,
            compression=compression,
        )
        stability_group.create_dataset(
            "eroded_core_voxel_count",
            data=stability_core_counts,
            compression=compression,
        )
        stability_group.create_dataset(
            "icc_absolute_agreement",
            data=stability_statistics[:, 0],
        )
        stability_group.create_dataset(
            "icc_complete_lesion_count",
            data=stability_statistics[:, 1].astype(np.int32),
        )
        stability_group.attrs["perturbation_order_json"] = json.dumps(
            config["stability"]["perturbations"]
        )

        panels_group = output.create_group("panels", track_order=True)
        for panel, model in panel_models.items():
            group = panels_group.create_group(panel, track_order=True)
            group.attrs["selected_k"] = int(model["selected_k"])
            group.attrs["selected_seed"] = int(model["selected_seed"])
            group.attrs["selection_passed_all_gates"] = bool(
                model["selection_passed_all_gates"]
            )
            group.attrs["fit_split_role"] = config["inputs"]["fit_split_role"]
            group.attrs["external_refit"] = False
            group.attrs["development_patient_count"] = int(
                model["patient_count"]
            )
            group.attrs["development_lesion_count"] = int(
                model["lesion_count"]
            )
            group.attrs["development_voxel_count"] = int(
                len(model["matrix_transformed"])
            )
            group.attrs["external_patient_count"] = int(
                model["external_patient_count"]
            )
            group.attrs["external_lesion_count"] = int(
                model["external_lesion_count"]
            )
            group.attrs["external_voxel_count"] = int(
                model["external_transformed_voxel_count"]
            )
            write_string_dataset(
                group,
                "selected_feature_names",
                model["selected_feature_names"],
            )
            group.create_dataset("imputation", data=model["imputation"])
            group.create_dataset("robust_center", data=model["center"])
            group.create_dataset("robust_scale", data=model["scale"])
            if model["pca"] is not None:
                pca_group = group.create_group("pca")
                pca_group.create_dataset("mean", data=model["pca"]["mean"])
                pca_group.create_dataset(
                    "components", data=model["pca"]["components"]
                )
                pca_group.create_dataset(
                    "explained_variance",
                    data=model["pca"]["explained_variance"],
                )
                pca_group.create_dataset(
                    "explained_variance_ratio",
                    data=model["pca"]["explained_variance_ratio"],
                )
                pca_group.attrs["retained_variance"] = float(
                    model["pca"]["retained_variance"]
                )
            group.create_dataset(
                "centroids_transformed", data=model["centroids_transformed"]
            )
            group.create_dataset(
                "centroids_original_features",
                data=model["centroids_original_features"],
            )
            group.create_dataset(
                "development_cluster_prevalence",
                data=model["development_prevalence"],
            )
            group.create_dataset(
                "external_cluster_prevalence",
                data=model["external_prevalence"],
            )
            group.attrs["development_distance_mean"] = float(
                model["development_distance_mean"]
            )
            group.attrs["external_distance_mean"] = float(
                model["external_distance_mean"]
            )
            group.attrs["external_distance_p95"] = float(
                model["external_distance_p95"]
            )
        output.attrs["complete"] = True
        output.flush()


def render_qc_pdf(
    path: Path,
    feature_selection: pd.DataFrame,
    metrics: pd.DataFrame,
    panel_models: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> None:
    with PdfPages(path) as pdf:
        figure = plt.figure(figsize=(11.7, 8.3))
        figure.text(0.08, 0.88, "Fase 6 · Descubrimiento de hábitats", fontsize=22)
        lines = [
            f"Protocolo: {config['protocol']['id']}",
            "Ajuste: solo desarrollo · transferencia externa sin reajuste",
        ]
        for panel, model in panel_models.items():
            lines.append(
                f"{panel}: k={model['selected_k']} · "
                f"{len(model['selected_feature_names'])} variables · "
                f"gate={'PASS' if model['selection_passed_all_gates'] else 'FAIL'}"
            )
        figure.text(0.08, 0.72, "\n".join(lines), fontsize=14, linespacing=1.8)
        figure.text(
            0.08,
            0.18,
            "ISUP, csPCa y variables clínicas no participaron.",
            fontsize=13,
        )
        plt.axis("off")
        pdf.savefig(figure)
        plt.close(figure)

        radiomics = feature_selection.loc[
            (feature_selection["panel"] == "panel_b")
            & (feature_selection["feature_role"] == "local_radiomics")
        ].sort_values("icc_absolute_agreement")
        figure, axis = plt.subplots(figsize=(11.7, 8.3))
        colors = np.where(
            radiomics["selected_for_clustering"], "#2c7fb8", "#bdbdbd"
        )
        axis.barh(
            radiomics["feature_name"].str.replace("original_", "", regex=False),
            radiomics["icc_absolute_agreement"],
            color=colors,
        )
        axis.axvline(
            float(config["stability"]["minimum_icc"]),
            color="red",
            linestyle="--",
            label="ICC mínimo",
        )
        axis.set_xlim(min(-0.1, radiomics["icc_absolute_agreement"].min()), 1.02)
        axis.set_title("Estabilidad ante perturbaciones de máscara")
        axis.legend()
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        figure, axes = plt.subplots(2, 2, figsize=(11.7, 8.3))
        metric_specs = [
            ("silhouette", "Silhouette", True),
            ("calinski_harabasz", "Calinski–Harabasz", True),
            ("davies_bouldin", "Davies–Bouldin", False),
            (
                "bootstrap_adjusted_rand_index_median",
                "Bootstrap ARI",
                True,
            ),
        ]
        for axis, (column, title, _) in zip(axes.ravel(), metric_specs):
            for panel, group in metrics.groupby("panel"):
                axis.plot(group["k"], group[column], marker="o", label=panel)
                selected = group.loc[group["selected"]]
                axis.scatter(selected["k"], selected[column], s=90)
            axis.set_title(title)
            axis.set_xlabel("k")
            axis.grid(alpha=0.25)
        axes[0, 0].legend()
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        figure, axes = plt.subplots(2, 1, figsize=(11.7, 8.3))
        for axis, (panel, model) in zip(axes, panel_models.items()):
            image = axis.imshow(
                model["centroids_original_features"],
                aspect="auto",
                cmap="coolwarm",
            )
            axis.set_yticks(range(model["selected_k"]))
            axis.set_yticklabels(
                [f"Hábitat {index + 1}" for index in range(model["selected_k"])]
            )
            axis.set_xticks(range(len(model["selected_feature_names"])))
            axis.set_xticklabels(
                model["selected_feature_names"], rotation=75, ha="right", fontsize=7
            )
            axis.set_title(f"{panel}: centroides en unidades originales")
            figure.colorbar(image, ax=axis, fraction=0.02)
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(11.7, 8.3))
        for axis, (panel, model) in zip(axes, panel_models.items()):
            positions = np.arange(model["selected_k"])
            width = 0.38
            axis.bar(
                positions - width / 2,
                model["development_prevalence"],
                width,
                label="Desarrollo",
            )
            axis.bar(
                positions + width / 2,
                model["external_prevalence"],
                width,
                label="Externo",
            )
            axis.set_xticks(positions)
            axis.set_xticklabels(
                [f"H{index + 1}" for index in positions]
            )
            axis.set_ylim(0, 1)
            axis.set_title(panel)
            axis.set_ylabel("Prevalencia ponderada")
            axis.legend()
        figure.tight_layout()
        pdf.savefig(figure)
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--max-stability-cases", type=int)
    parser.add_argument("--max-lesions-per-split", type=int)
    parser.add_argument("--bootstrap-repetitions", type=int)
    parser.add_argument("--minimum-stability-lesions", type=int)
    parser.add_argument("--candidate-k", type=int, action="append")
    parser.add_argument("--seed", type=int, action="append")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.minimum_stability_lesions is not None:
        config["stability"]["minimum_complete_lesions_per_feature"] = int(
            args.minimum_stability_lesions
        )
    workers = int(args.workers or config["execution"]["workers"])
    candidate_k = [
        int(value)
        for value in (
            args.candidate_k or config["clustering"]["candidate_k"]
        )
    ]
    seeds = [
        int(value)
        for value in (args.seed or config["clustering"]["random_seeds"])
    ]
    bootstrap_repetitions = int(
        args.bootstrap_repetitions
        if args.bootstrap_repetitions is not None
        else config["clustering"]["bootstrap"]["repetitions"]
    )
    full_scope = not any(
        [
            args.max_stability_cases is not None,
            args.max_lesions_per_split is not None,
            args.bootstrap_repetitions is not None,
            args.minimum_stability_lesions is not None,
            args.candidate_k,
            args.seed,
        ]
    )

    phase5_path = resolve_project_path(config["inputs"]["phase5_container"])
    phase5_summary_path = resolve_project_path(config["inputs"]["phase5_summary"])
    phase4_path = resolve_project_path(config["inputs"]["phase4_container"])
    phase5_config_path = resolve_project_path(config["inputs"]["phase5_config"])
    for path in (
        phase5_path,
        phase5_summary_path,
        phase4_path,
        phase5_config_path,
    ):
        require(path.is_file(), f"Missing phase 6 input: {path}")
    phase5_summary = json.loads(
        phase5_summary_path.read_text(encoding="utf-8")
    )
    require(
        phase5_summary["status"] == "PASS"
        and bool(phase5_summary["authoritative_validation"]),
        "Phase 5 did not pass authoritative validation",
    )
    phase5_config = yaml.safe_load(
        phase5_config_path.read_text(encoding="utf-8")
    )
    with h5py.File(phase5_path, "r") as phase5:
        require(bool(phase5.attrs["complete"]), "Phase 5 HDF5 is incomplete")
        require(
            phase5.attrs["protocol_id"]
            == config["protocol"]["required_phase5_protocol"],
            "Unexpected phase 5 protocol",
        )
        require(not bool(phase5.attrs["outcomes_used"]), "Phase 5 used outcomes")
        require(
            not bool(phase5.attrs["clinical_variables_used"]),
            "Phase 5 used clinical variables",
        )
        panel_a_names = json.loads(
            phase5.attrs["panel_a_feature_names_json"]
        )
        panel_b_names = json.loads(
            phase5.attrs["panel_b_feature_names_json"]
        )

    output_directory = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_project_path(config["storage"]["output_directory"])
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    target_paths = {
        "model_container": output_directory
        / config["storage"]["model_container"],
        "feature_selection": output_directory
        / config["storage"]["feature_selection"],
        "k_selection_metrics": output_directory
        / config["storage"]["k_selection_metrics"],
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
        f"Outputs already exist; pass --overwrite: {existing}",
    )
    temporary_directory = Path(
        tempfile.mkdtemp(prefix=".phase6_", dir=output_directory)
    )
    temporary_paths = {
        name: temporary_directory / path.name
        for name, path in target_paths.items()
    }
    try:
        fit_exclusions = load_fit_exclusions(config)
        (
            stability_names,
            stability_lesions,
            stability_values,
            stability_core_counts,
            stability_statistics,
        ) = compute_stability(
            phase4_path,
            phase5_path,
            phase5_config,
            config,
            workers,
            args.max_stability_cases,
            fit_exclusions,
        )

        maximum_voxels = int(
            config["voxel_sampling"]["maximum_voxels_per_lesion"]
        )
        sampling_seed = int(config["voxel_sampling"]["random_seed"])
        development_a = collect_sample(
            phase5_path,
            "panel_a",
            panel_a_names,
            config["inputs"]["fit_split_role"],
            maximum_voxels,
            sampling_seed,
            args.max_lesions_per_split,
            fit_exclusions,
        )
        development_b_all = collect_sample(
            phase5_path,
            "panel_b",
            panel_b_names,
            config["inputs"]["fit_split_role"],
            maximum_voxels,
            sampling_seed,
            args.max_lesions_per_split,
            fit_exclusions,
        )
        selected_b, selection_b, selected_correlation = select_panel_b_features(
            panel_b_names,
            stability_names,
            stability_statistics,
            development_b_all,
            config,
        )
        selection_a = panel_a_selection_rows(panel_a_names, development_a)
        feature_selection = pd.concat(
            [selection_a, selection_b], ignore_index=True
        )
        feature_selection.to_csv(
            temporary_paths["feature_selection"], index=False
        )

        development_b = {
            **development_b_all,
            "matrix": development_b_all["matrix"][
                :, [panel_b_names.index(name) for name in selected_b]
            ],
        }
        panel_a_model = prepare_panel(
            development_a,
            panel_a_names,
            panel_a_names,
            config,
            use_pca=False,
        )
        panel_b_model = prepare_panel(
            development_b,
            selected_b,
            selected_b,
            config,
            use_pca=True,
        )

        external_a = collect_sample(
            phase5_path,
            "panel_a",
            panel_a_names,
            config["inputs"]["transfer_split_role"],
            maximum_voxels,
            sampling_seed,
            args.max_lesions_per_split,
        )
        external_b = collect_sample(
            phase5_path,
            "panel_b",
            selected_b,
            config["inputs"]["transfer_split_role"],
            maximum_voxels,
            sampling_seed,
            args.max_lesions_per_split,
        )

        metrics_parts: list[pd.DataFrame] = []
        references_by_panel: dict[str, dict[int, dict[str, Any]]] = {}
        for panel, model in (
            ("panel_a", panel_a_model),
            ("panel_b", panel_b_model),
        ):
            metrics, references = fit_panel_candidates(
                panel,
                model,
                config,
                candidate_k,
                seeds,
                bootstrap_repetitions,
                workers,
            )
            metrics_parts.append(metrics)
            references_by_panel[panel] = references
        k_metrics = pd.concat(metrics_parts, ignore_index=True)
        k_metrics.to_csv(
            temporary_paths["k_selection_metrics"], index=False
        )

        panel_models = {
            "panel_a": finalize_panel_model(
                panel_a_model,
                k_metrics.loc[k_metrics["panel"].eq("panel_a")],
                references_by_panel["panel_a"],
                external_a,
                panel_a_names,
            ),
            "panel_b": finalize_panel_model(
                panel_b_model,
                k_metrics.loc[k_metrics["panel"].eq("panel_b")],
                references_by_panel["panel_b"],
                external_b,
                selected_b,
            ),
        }
        config_sha256 = sha256_file(config_path)
        phase5_sha256 = sha256_file(phase5_path)
        write_model_container(
            temporary_paths["model_container"],
            config,
            config_sha256,
            phase5_sha256,
            stability_names,
            stability_lesions,
            stability_values,
            stability_core_counts,
            stability_statistics,
            panel_models,
            full_scope,
        )
        if not args.skip_pdf:
            render_qc_pdf(
                temporary_paths["qc_report"],
                feature_selection,
                k_metrics,
                panel_models,
                config,
            )

        stability_icc = stability_statistics[:, 0]
        summary = {
            "status": (
                "PASS"
                if full_scope
                and all(
                    model["selection_passed_all_gates"]
                    for model in panel_models.values()
                )
                else (
                    "PASS_SUBSET"
                    if not full_scope
                    else "QC_GATE_NOT_MET"
                )
            ),
            "protocol_id": config["protocol"]["id"],
            "run_scope": "full" if full_scope else "subset",
            "outcomes_used": False,
            "clinical_variables_used": False,
            "locked_test_processed": False,
            "fit_scope": config["inputs"]["fit_split_role"],
            "fit_excluded_case_count": len(fit_exclusions),
            "external_refit": False,
            "stability_lesion_count": len(stability_lesions),
            "radiomics_feature_count_evaluated": len(stability_names),
            "radiomics_feature_count_icc_pass": int(
                np.sum(
                    np.isfinite(stability_icc)
                    & (
                        stability_icc
                        >= float(config["stability"]["minimum_icc"])
                    )
                )
            ),
            "radiomics_icc_minimum": float(np.nanmin(stability_icc)),
            "radiomics_icc_median": float(np.nanmedian(stability_icc)),
            "panel_a_selected_feature_count": len(
                panel_models["panel_a"]["selected_feature_names"]
            ),
            "panel_b_selected_feature_count_before_pca": len(
                panel_models["panel_b"]["selected_feature_names"]
            ),
            "panel_b_pca_component_count": int(
                panel_models["panel_b"]["pca"]["component_count"]
            ),
            "panel_b_pca_retained_variance": float(
                panel_models["panel_b"]["pca"]["retained_variance"]
            ),
            "panel_a_selected_k": int(panel_models["panel_a"]["selected_k"]),
            "panel_b_selected_k": int(panel_models["panel_b"]["selected_k"]),
            "panel_a_all_gates_passed": bool(
                panel_models["panel_a"]["selection_passed_all_gates"]
            ),
            "panel_b_all_gates_passed": bool(
                panel_models["panel_b"]["selection_passed_all_gates"]
            ),
            "bootstrap_repetitions_per_panel_k": bootstrap_repetitions,
            "candidate_k": candidate_k,
            "random_seeds": seeds,
            "config_sha256": config_sha256,
            "phase5_container_sha256": phase5_sha256,
            "runtime_seconds": float(time.perf_counter() - started),
            "filesystem_output_count": 4 if args.skip_pdf else 5,
        }
        temporary_paths["summary"].write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for name, target in target_paths.items():
            if name == "qc_report" and args.skip_pdf:
                continue
            os.replace(temporary_paths[name], target)
        print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


if __name__ == "__main__":
    main()
