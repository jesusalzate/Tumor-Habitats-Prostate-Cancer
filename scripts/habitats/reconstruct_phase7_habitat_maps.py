#!/usr/bin/env python3
"""Apply frozen phase 6 models and reconstruct compact lesion habitat maps."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import ndimage

try:
    from .build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from .discover_phase6_habitats import apply_robust_transform, transform_pca
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from discover_phase6_habitats import apply_robust_transform, transform_pca


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase7_habitat_maps_v1.yaml"
)
PANEL_DATASETS = {
    "panel_a": "panel_a_features",
    "panel_b": "panel_b_features",
}
MODALITIES = ("t2w", "adc", "hbv")


def safe_feature_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def string_values(dataset: h5py.Dataset) -> list[str]:
    return [
        value.decode() if isinstance(value, bytes) else str(value)
        for value in dataset[:]
    ]


def load_models(path: Path) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    with h5py.File(path, "r") as container:
        require(bool(container.attrs["complete"]), "Phase 6 model HDF5 incomplete")
        for panel, group in container["panels"].items():
            pca = None
            if "pca" in group:
                pca_group = group["pca"]
                pca = {
                    "mean": np.asarray(pca_group["mean"], dtype=np.float64),
                    "components": np.asarray(
                        pca_group["components"], dtype=np.float64
                    ),
                }
            models[str(panel)] = {
                "selected_feature_names": string_values(
                    group["selected_feature_names"]
                ),
                "imputation": np.asarray(group["imputation"], dtype=np.float64),
                "center": np.asarray(group["robust_center"], dtype=np.float64),
                "scale": np.asarray(group["robust_scale"], dtype=np.float64),
                "pca": pca,
                "centroids_transformed": np.asarray(
                    group["centroids_transformed"], dtype=np.float64
                ),
                "centroids_original_features": np.asarray(
                    group["centroids_original_features"], dtype=np.float64
                ),
                "selected_k": int(group.attrs["selected_k"]),
                "selected_seed": int(group.attrs["selected_seed"]),
            }
    return models


def profile_names(model: dict[str, Any]) -> list[str]:
    names = model["selected_feature_names"]
    centroids = np.asarray(model["centroids_original_features"], dtype=np.float64)
    labels = ["low", "mid", "high"]
    modality_ranks: dict[str, list[str]] = {}
    for modality in ("adc_intensity", "hbv_intensity", "t2w_intensity"):
        values = centroids[:, names.index(modality)]
        order = np.argsort(values, kind="mergesort")
        ranks = [""] * len(values)
        for rank, index in enumerate(order):
            if len(values) == 1:
                descriptor = "single"
            elif len(values) == 2:
                descriptor = ("low", "high")[rank]
            elif len(values) == 3:
                descriptor = labels[rank]
            else:
                descriptor = f"rank{rank + 1}"
            ranks[int(index)] = descriptor
        modality_ranks[modality] = ranks
    return [
        (
            f"H{index + 1}_ADC-{modality_ranks['adc_intensity'][index]}"
            f"_HBV-{modality_ranks['hbv_intensity'][index]}"
            f"_T2W-{modality_ranks['t2w_intensity'][index]}"
        )
        for index in range(len(centroids))
    ]


def assign_habitats(
    matrix: np.ndarray, model: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scaled = apply_robust_transform(
        matrix,
        model["imputation"],
        model["center"],
        model["scale"],
    )
    transformed = transform_pca(scaled, model["pca"])
    centroids = model["centroids_transformed"]
    distances = np.sqrt(
        ((transformed[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    )
    order = np.argsort(distances, axis=1)
    nearest = distances[np.arange(len(distances)), order[:, 0]]
    second = distances[np.arange(len(distances)), order[:, 1]]
    uncertainty = 2.0 * nearest / np.maximum(nearest + second, 1e-12)
    labels = order[:, 0].astype(np.uint8) + 1
    require(
        np.all((uncertainty >= 0) & (uncertainty <= 1 + 1e-8)),
        "Assignment uncertainty is outside [0, 1]",
    )
    return labels, uncertainty.astype(np.float32), nearest.astype(np.float32)


def remove_small_components(
    dense_labels: np.ndarray,
    voxel_volume_ml: float,
    minimum_volume_ml: float,
    connectivity: int,
) -> np.ndarray:
    output = np.asarray(dense_labels, dtype=np.uint8).copy()
    structure = ndimage.generate_binary_structure(3, 3 if connectivity == 26 else 1)
    for label in sorted(int(value) for value in np.unique(output) if value > 0):
        components, count = ndimage.label(output == label, structure=structure)
        if not count:
            continue
        sizes = np.bincount(components.ravel())
        for component in range(1, count + 1):
            if sizes[component] * voxel_volume_ml < minimum_volume_ml:
                output[components == component] = 0
    return output


def exposed_surface_area_mm2(
    mask: np.ndarray, spacing_xyz: tuple[float, float, float]
) -> float:
    if not np.any(mask):
        return 0.0
    spacing_x, spacing_y, spacing_z = spacing_xyz
    face_areas = (
        spacing_x * spacing_y,
        spacing_x * spacing_z,
        spacing_y * spacing_z,
    )
    area = 0.0
    for axis, face_area in enumerate(face_areas):
        padding = [(0, 0), (0, 0), (0, 0)]
        padding[axis] = (1, 1)
        differences = np.diff(
            np.pad(mask.astype(np.int8), padding, mode="constant"),
            axis=axis,
        )
        area += np.count_nonzero(differences) * face_area
    return float(area)


def pairwise_adjacency(
    labels: np.ndarray,
    k: int,
    spacing_xyz: tuple[float, float, float],
) -> dict[tuple[int, int], tuple[int, float]]:
    spacing_x, spacing_y, spacing_z = spacing_xyz
    face_areas = (
        spacing_x * spacing_y,
        spacing_x * spacing_z,
        spacing_y * spacing_z,
    )
    counts = {(first, second): 0 for first in range(1, k + 1) for second in range(first + 1, k + 1)}
    areas = {key: 0.0 for key in counts}
    for axis, face_area in enumerate(face_areas):
        first_slices = [slice(None), slice(None), slice(None)]
        second_slices = [slice(None), slice(None), slice(None)]
        first_slices[axis] = slice(0, -1)
        second_slices[axis] = slice(1, None)
        first_values = labels[tuple(first_slices)]
        second_values = labels[tuple(second_slices)]
        valid = (
            (first_values > 0)
            & (second_values > 0)
            & (first_values != second_values)
        )
        for first, second in counts:
            matches = valid & (
                ((first_values == first) & (second_values == second))
                | ((first_values == second) & (second_values == first))
            )
            count = int(matches.sum())
            counts[(first, second)] += count
            areas[(first, second)] += count * face_area
    return {key: (counts[key], float(areas[key])) for key in counts}


def habitat_descriptors(
    labels: np.ndarray,
    regularized: np.ndarray,
    uncertainty: np.ndarray,
    minimum_distance: np.ndarray,
    selected_raw_features: np.ndarray,
    selected_feature_names: list[str],
    coordinates: np.ndarray,
    shape: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
    k: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    lesion = np.zeros(shape, dtype=bool)
    lesion[coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]] = True
    dense_labels = np.zeros(shape, dtype=np.uint8)
    dense_labels[coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]] = labels
    spacing_zyx = tuple(float(value) for value in spacing_xyz[::-1])
    distance_to_outside = ndimage.distance_transform_edt(
        lesion, sampling=spacing_zyx
    )
    maximum_distance = float(distance_to_outside[lesion].max())
    core_threshold = (
        maximum_distance
        * float(
            config["descriptors"]["lesion_core"][
                "threshold_fraction_of_maximum_distance"
            ]
        )
    )
    core = lesion & (distance_to_outside >= core_threshold)
    voxel_volume_ml = float(np.prod(spacing_xyz) / 1000.0)
    fractions = np.asarray([(labels == habitat).mean() for habitat in range(1, k + 1)])
    positive_fractions = fractions[fractions > 0]
    entropy = float(-np.sum(positive_fractions * np.log(positive_fractions)))
    row: dict[str, Any] = {
        "voxel_count": int(len(labels)),
        "lesion_volume_ml": float(len(labels) * voxel_volume_ml),
        "habitat_count": int(k),
        "shannon_entropy": entropy,
        "mean_assignment_uncertainty": float(np.mean(uncertainty)),
        "p95_assignment_uncertainty": float(np.percentile(uncertainty, 95)),
        "mean_minimum_centroid_distance": float(np.mean(minimum_distance)),
        "p95_minimum_centroid_distance": float(
            np.percentile(minimum_distance, 95)
        ),
        "regularized_removed_voxel_count": int(np.count_nonzero(regularized == 0)),
        "regularized_removed_fraction": float(np.mean(regularized == 0)),
        "lesion_maximum_distance_to_border_mm": maximum_distance,
        "lesion_core_threshold_mm": core_threshold,
    }
    structure = ndimage.generate_binary_structure(3, 3)
    for habitat in range(1, k + 1):
        habitat_mask = dense_labels == habitat
        voxel_count = int(habitat_mask.sum())
        volume_ml = voxel_count * voxel_volume_ml
        components, component_count = ndimage.label(
            habitat_mask, structure=structure
        )
        component_sizes = np.bincount(components.ravel())[1:]
        largest_fraction = (
            float(component_sizes.max() / voxel_count)
            if voxel_count and len(component_sizes)
            else 0.0
        )
        surface_area = exposed_surface_area_mm2(habitat_mask, spacing_xyz)
        prefix = f"h{habitat}"
        row.update(
            {
                f"{prefix}_voxel_count": voxel_count,
                f"{prefix}_volume_ml": float(volume_ml),
                f"{prefix}_fraction": float(voxel_count / len(labels)),
                f"{prefix}_connected_component_count": int(component_count),
                f"{prefix}_largest_component_fraction": largest_fraction,
                f"{prefix}_surface_area_mm2": surface_area,
                f"{prefix}_surface_to_volume_ratio_per_mm": (
                    float(surface_area / (volume_ml * 1000.0))
                    if volume_ml > 0
                    else np.nan
                ),
                f"{prefix}_median_distance_to_lesion_border_mm": (
                    float(np.median(distance_to_outside[habitat_mask]))
                    if voxel_count
                    else np.nan
                ),
                f"{prefix}_core_fraction": (
                    float(np.count_nonzero(habitat_mask & core) / voxel_count)
                    if voxel_count
                    else np.nan
                ),
                f"{prefix}_mean_assignment_uncertainty": (
                    float(np.mean(uncertainty[labels == habitat]))
                    if voxel_count
                    else np.nan
                ),
            }
        )
        for feature_index, feature_name in enumerate(selected_feature_names):
            row[
                f"{prefix}_median__{safe_feature_name(feature_name)}"
            ] = (
                float(
                    np.nanmedian(
                        selected_raw_features[
                            labels == habitat, feature_index
                        ]
                    )
                )
                if voxel_count
                else np.nan
            )
    adjacency = pairwise_adjacency(dense_labels, k, spacing_xyz)
    total_boundary = sum(value[1] for value in adjacency.values())
    for (first, second), (face_count, area) in adjacency.items():
        row[f"h{first}_h{second}_adjacent_face_count"] = int(face_count)
        row[f"h{first}_h{second}_boundary_area_mm2"] = float(area)
        row[f"h{first}_h{second}_boundary_area_fraction"] = (
            float(area / total_boundary) if total_boundary > 0 else 0.0
        )
    return row


def process_case(
    case_id: str,
    phase5_path: str,
    models: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    with h5py.File(phase5_path, "r") as phase5:
        case_group = phase5["cases"][case_id]
        shape = tuple(int(value) for value in case_group.attrs["shape_zyx"])
        spacing = tuple(
            float(value) for value in case_group.attrs["spacing_xyz_mm"]
        )
        full_names = {
            panel: json.loads(phase5.attrs[f"{panel}_feature_names_json"])
            for panel in config["mapping"]["panels"]
        }
        lesions: list[dict[str, Any]] = []
        descriptor_rows: list[dict[str, Any]] = []
        for lesion_id, lesion_group in case_group["lesions"].items():
            coordinates = np.asarray(
                lesion_group["index_zyx"], dtype=np.int32
            )
            panel_results: dict[str, dict[str, Any]] = {}
            for panel in config["mapping"]["panels"]:
                dataset_name = PANEL_DATASETS[panel]
                if dataset_name not in lesion_group:
                    continue
                model = models[panel]
                source_names = full_names[panel]
                selected_indices = [
                    source_names.index(name)
                    for name in model["selected_feature_names"]
                ]
                full_matrix = np.asarray(
                    lesion_group[dataset_name], dtype=np.float64
                )
                selected_raw = full_matrix[:, selected_indices]
                labels, uncertainty, minimum_distance = assign_habitats(
                    selected_raw, model
                )
                dense = np.zeros(shape, dtype=np.uint8)
                dense[
                    coordinates[:, 0],
                    coordinates[:, 1],
                    coordinates[:, 2],
                ] = labels
                voxel_volume_ml = float(np.prod(spacing) / 1000.0)
                regularized_dense = remove_small_components(
                    dense,
                    voxel_volume_ml,
                    float(
                        config["spatial_postprocessing"][
                            "minimum_component_volume_ml"
                        ]
                    ),
                    int(config["spatial_postprocessing"]["connectivity_3d"]),
                )
                regularized = regularized_dense[
                    coordinates[:, 0],
                    coordinates[:, 1],
                    coordinates[:, 2],
                ]
                descriptors = habitat_descriptors(
                    labels,
                    regularized,
                    uncertainty,
                    minimum_distance,
                    selected_raw,
                    model["selected_feature_names"],
                    coordinates,
                    shape,
                    spacing,
                    model["selected_k"],
                    config,
                )
                descriptor_rows.append(
                    {
                        "case_id": case_id,
                        "cohort_id": str(case_group.attrs["cohort_id"]),
                        "patient_key": str(case_group.attrs["patient_key"]),
                        "protocol_role": str(case_group.attrs["protocol_role"]),
                        "split_role": str(case_group.attrs["split_role"]),
                        "cv_fold": int(case_group.attrs["cv_fold"]),
                        "annotation_variant": str(
                            case_group.attrs["annotation_variant"]
                        ),
                        "lesion_id": str(lesion_id),
                        "lesion_key": str(lesion_group.attrs["lesion_key"]),
                        "panel": panel,
                        **descriptors,
                    }
                )
                panel_results[panel] = {
                    "raw_labels": labels,
                    "regularized_labels": regularized,
                    "uncertainty": uncertainty,
                    "minimum_centroid_distance": minimum_distance,
                }
            lesions.append(
                {
                    "lesion_id": str(lesion_id),
                    "lesion_key": str(lesion_group.attrs["lesion_key"]),
                    "coordinates": coordinates,
                    "panels": panel_results,
                }
            )
        return {
            "case_id": case_id,
            "attrs": {
                key: case_group.attrs[key]
                for key in (
                    "cohort_id",
                    "patient_key",
                    "protocol_role",
                    "split_role",
                    "annotation_variant",
                    "cv_fold",
                    "shape_zyx",
                    "spacing_xyz_mm",
                    "origin_xyz",
                    "direction_row_major",
                )
            },
            "lesions": lesions,
            "descriptors": descriptor_rows,
        }


def write_case(
    cases_group: h5py.Group,
    result: dict[str, Any],
    compression: str,
) -> None:
    case_group = cases_group.create_group(result["case_id"], track_order=True)
    for key, value in result["attrs"].items():
        case_group.attrs[key] = value
    lesions_group = case_group.create_group("lesions", track_order=True)
    for lesion in result["lesions"]:
        lesion_group = lesions_group.create_group(
            lesion["lesion_id"], track_order=True
        )
        lesion_group.attrs["lesion_key"] = lesion["lesion_key"]
        lesion_group.create_dataset(
            "index_zyx", data=lesion["coordinates"], compression=compression
        )
        panels_group = lesion_group.create_group("panels", track_order=True)
        for panel, values in lesion["panels"].items():
            panel_group = panels_group.create_group(panel, track_order=True)
            for name, array in values.items():
                panel_group.create_dataset(
                    name, data=array, compression=compression
                )


def choose_qc_lesions(
    descriptors: pd.DataFrame, config: dict[str, Any]
) -> list[str]:
    eligible = descriptors.loc[descriptors["panel"].eq("panel_b")].copy()
    selected = [
        lesion
        for lesion in config["quality_control"]["always_include_lesions"]
        if lesion in set(eligible["lesion_key"])
    ]
    remaining = eligible.loc[~eligible["lesion_key"].isin(selected)]
    count = min(
        int(config["quality_control"]["qc_sample_lesions"]) - len(selected),
        len(remaining),
    )
    if count > 0:
        selected.extend(
            remaining.sample(
                n=count,
                random_state=int(config["execution"]["random_seed"]),
            )["lesion_key"].tolist()
        )
    return selected


def dense_from_lesion(
    lesion_group: h5py.Group,
    dataset_path: str,
    shape: tuple[int, int, int],
    fill: float = 0,
) -> np.ndarray:
    coordinates = np.asarray(lesion_group["index_zyx"], dtype=np.int32)
    values = np.asarray(lesion_group[dataset_path])
    output = np.full(shape, fill, dtype=values.dtype)
    output[
        coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
    ] = values
    return output


def render_qc_pdf(
    path: Path,
    map_path: Path,
    phase4_path: Path,
    lesion_keys: list[str],
) -> None:
    colors = ListedColormap(["#00000000", "#d7191c", "#2c7bb6", "#fdae61"])
    norm = BoundaryNorm([0, 1, 2, 3, 4], colors.N)
    with (
        PdfPages(path) as pdf,
        h5py.File(map_path, "r") as maps,
        h5py.File(phase4_path, "r") as phase4,
    ):
        for lesion_key in lesion_keys:
            case_id, lesion_id = lesion_key.rsplit("__", 1)
            case_group = maps["cases"][case_id]
            lesion_group = case_group["lesions"][lesion_id]
            shape = tuple(int(value) for value in case_group.attrs["shape_zyx"])
            coordinates = np.asarray(lesion_group["index_zyx"], dtype=np.int32)
            lesion = np.zeros(shape, dtype=bool)
            lesion[
                coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
            ] = True
            z = int(np.argmax(lesion.sum(axis=(1, 2))))
            figure, axes = plt.subplots(2, 3, figsize=(12, 8))
            phase4_group = phase4["cases"][case_id]
            for column, modality in enumerate(MODALITIES):
                image = np.asarray(phase4_group[modality], dtype=np.float32)
                axes[0, column].imshow(
                    image[z], cmap="gray", origin="lower", vmin=-3, vmax=3
                )
                axes[0, column].contour(
                    lesion[z].astype(float), [0.5], colors=["red"], linewidths=0.8
                )
                axes[0, column].set_title(modality.upper())
                axes[0, column].axis("off")
            for column, panel in enumerate(("panel_a", "panel_b")):
                labels = dense_from_lesion(
                    lesion_group,
                    f"panels/{panel}/raw_labels",
                    shape,
                )
                axes[1, column].imshow(
                    np.asarray(phase4_group["t2w"])[z],
                    cmap="gray",
                    origin="lower",
                    vmin=-3,
                    vmax=3,
                )
                axes[1, column].imshow(
                    labels[z], cmap=colors, norm=norm, origin="lower", alpha=0.8
                )
                axes[1, column].set_title(f"{panel} · mapa bruto")
                axes[1, column].axis("off")
            uncertainty = dense_from_lesion(
                lesion_group,
                "panels/panel_b/uncertainty",
                shape,
                fill=np.nan,
            )
            axes[1, 2].imshow(
                np.asarray(phase4_group["t2w"])[z],
                cmap="gray",
                origin="lower",
                vmin=-3,
                vmax=3,
            )
            uncertainty_image = axes[1, 2].imshow(
                uncertainty[z],
                cmap="magma",
                origin="lower",
                vmin=0,
                vmax=1,
                alpha=0.8,
            )
            axes[1, 2].set_title("Panel B · incertidumbre")
            axes[1, 2].axis("off")
            figure.colorbar(uncertainty_image, ax=axes[1, 2], fraction=0.046)
            figure.suptitle(f"{lesion_key} · z={z}")
            figure.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(figure, dpi=140)
            plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--max-cases", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    phase5_path = resolve_project_path(config["inputs"]["phase5_container"])
    phase6_path = resolve_project_path(config["inputs"]["phase6_models"])
    phase4_path = resolve_project_path(config["inputs"]["phase4_container"])
    phase5_summary = json.loads(
        resolve_project_path(config["inputs"]["phase5_summary"]).read_text(
            encoding="utf-8"
        )
    )
    phase6_summary = json.loads(
        resolve_project_path(config["inputs"]["phase6_summary"]).read_text(
            encoding="utf-8"
        )
    )
    require(
        phase5_summary["status"] == "PASS"
        and phase6_summary["status"] == "PASS"
        and bool(phase6_summary["authoritative_validation"]),
        "Phase 5 or 6 did not pass validation",
    )
    models = load_models(phase6_path)
    require(set(models) == set(config["mapping"]["panels"]), "Panel model mismatch")
    with h5py.File(phase5_path, "r") as phase5:
        require(bool(phase5.attrs["complete"]), "Phase 5 HDF5 incomplete")
        require(
            phase5.attrs["protocol_id"]
            == config["protocol"]["required_phase5_protocol"],
            "Unexpected phase 5 protocol",
        )
        case_ids = sorted(str(value) for value in phase5["cases"].keys())
    if args.case_id:
        requested = set(args.case_id)
        require(requested.issubset(case_ids), "Unknown requested case")
        case_ids = [case_id for case_id in case_ids if case_id in requested]
    if args.max_cases is not None:
        require(args.max_cases > 0, "--max-cases must be positive")
        case_ids = case_ids[: args.max_cases]
    full_scope = len(case_ids) == int(config["inputs"]["required_case_count"]) and not (
        args.case_id or args.max_cases
    )

    output_directory = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_project_path(config["storage"]["output_directory"])
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    target_paths = {
        "map_container": output_directory / config["storage"]["map_container"],
        "lesion_descriptors": output_directory
        / config["storage"]["lesion_descriptors"],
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
        tempfile.mkdtemp(prefix=".phase7_", dir=output_directory)
    )
    temporary_paths = {
        name: temporary_directory / target.name
        for name, target in target_paths.items()
    }
    try:
        results: list[dict[str, Any]] = []
        workers = max(1, int(args.workers or config["execution"]["workers"]))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_case,
                    case_id,
                    str(phase5_path),
                    models,
                    config,
                ): case_id
                for case_id in case_ids
            }
            for index, future in enumerate(as_completed(futures), start=1):
                case_id = futures[future]
                try:
                    results.append(future.result())
                except Exception as error:
                    raise RuntimeError(f"{case_id}: map reconstruction failed") from error
                if index % 50 == 0 or index == len(futures):
                    print(f"[{index:03d}/{len(futures):03d}] cases", flush=True)
        results.sort(key=lambda item: item["case_id"])
        compression = str(config["storage"]["compression"])
        descriptor_rows: list[dict[str, Any]] = []
        with h5py.File(
            temporary_paths["map_container"], "w", track_order=True
        ) as output:
            output.attrs["protocol_id"] = config["protocol"]["id"]
            output.attrs["parent_protocol"] = config["protocol"]["parent_protocol"]
            output.attrs["config_sha256"] = sha256_file(config_path)
            output.attrs["phase5_container_sha256"] = sha256_file(phase5_path)
            output.attrs["phase6_model_sha256"] = sha256_file(phase6_path)
            output.attrs["phase5_protocol_id"] = config["protocol"][
                "required_phase5_protocol"
            ]
            output.attrs["phase6_protocol_id"] = config["protocol"][
                "required_phase6_protocol"
            ]
            output.attrs["outcomes_used"] = False
            output.attrs["clinical_variables_used"] = False
            output.attrs["external_refit"] = False
            output.attrs["run_scope"] = "full" if full_scope else "subset"
            output.attrs["complete"] = False
            for panel, model in models.items():
                output.attrs[f"{panel}_profile_names_json"] = json.dumps(
                    profile_names(model)
                )
                output.attrs[f"{panel}_selected_feature_names_json"] = json.dumps(
                    model["selected_feature_names"]
                )
                output.attrs[f"{panel}_selected_k"] = int(model["selected_k"])
            cases_group = output.create_group("cases", track_order=True)
            for result in results:
                write_case(cases_group, result, compression)
                descriptor_rows.extend(result["descriptors"])
            output.attrs["case_count"] = len(results)
            output.attrs["lesion_count"] = sum(
                len(result["lesions"]) for result in results
            )
            output.attrs["complete"] = True
            output.flush()
        descriptors = pd.DataFrame(descriptor_rows).sort_values(
            ["case_id", "lesion_id", "panel"]
        )
        descriptors.to_csv(
            temporary_paths["lesion_descriptors"], index=False
        )
        panel_counts = descriptors.groupby("panel").size().to_dict()
        if full_scope:
            require(
                panel_counts
                == {
                    str(key): int(value)
                    for key, value in config["inputs"][
                        "required_panel_map_counts"
                    ].items()
                },
                "Unexpected full-scope panel map counts",
            )
        if not args.skip_pdf:
            qc_lesions = choose_qc_lesions(descriptors, config)
            render_qc_pdf(
                temporary_paths["qc_report"],
                temporary_paths["map_container"],
                phase4_path,
                qc_lesions,
            )
        else:
            qc_lesions = []
        summary = {
            "status": "PASS" if full_scope else "PASS_SUBSET",
            "protocol_id": config["protocol"]["id"],
            "run_scope": "full" if full_scope else "subset",
            "outcomes_used": False,
            "clinical_variables_used": False,
            "locked_test_processed": False,
            "external_refit": False,
            "case_count": len(results),
            "lesion_count": sum(len(result["lesions"]) for result in results),
            "panel_a_map_count": int(panel_counts.get("panel_a", 0)),
            "panel_b_map_count": int(panel_counts.get("panel_b", 0)),
            "descriptor_row_count": len(descriptors),
            "panel_a_selected_k": int(models["panel_a"]["selected_k"]),
            "panel_b_selected_k": int(models["panel_b"]["selected_k"]),
            "primary_map": config["mapping"]["primary_map"],
            "secondary_minimum_component_volume_ml": float(
                config["spatial_postprocessing"]["minimum_component_volume_ml"]
            ),
            "mean_panel_a_removed_fraction": float(
                descriptors.loc[
                    descriptors["panel"].eq("panel_a"),
                    "regularized_removed_fraction",
                ].mean()
            ),
            "mean_panel_b_removed_fraction": float(
                descriptors.loc[
                    descriptors["panel"].eq("panel_b"),
                    "regularized_removed_fraction",
                ].mean()
            ),
            "mean_panel_a_assignment_uncertainty": float(
                descriptors.loc[
                    descriptors["panel"].eq("panel_a"),
                    "mean_assignment_uncertainty",
                ].mean()
            ),
            "mean_panel_b_assignment_uncertainty": float(
                descriptors.loc[
                    descriptors["panel"].eq("panel_b"),
                    "mean_assignment_uncertainty",
                ].mean()
            ),
            "qc_lesion_keys": qc_lesions,
            "qc_page_count": len(qc_lesions),
            "config_sha256": sha256_file(config_path),
            "phase5_container_sha256": sha256_file(phase5_path),
            "phase6_model_sha256": sha256_file(phase6_path),
            "runtime_seconds": float(time.perf_counter() - started),
            "filesystem_output_count": 3 if args.skip_pdf else 4,
            "dense_nifti_policy": config["storage"]["dense_nifti_policy"],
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
