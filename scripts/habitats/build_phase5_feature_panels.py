#!/usr/bin/env python3
"""Build compact per-lesion intensity and local-radiomics feature panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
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
import SimpleITK as sitk
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from radiomics import featureextractor, setVerbosity
from scipy import ndimage
from scipy.optimize import linear_sum_assignment


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase5_feature_panels_v1.yaml"
)
MODALITIES = ("t2w", "adc", "hbv")
RADIOMICS_PREFIXES = {
    "firstorder": "firstorder",
    "glcm": "glcm",
    "glrlm": "glrlm",
    "ngtdm": "ngtdm",
}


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


def image_from_array_and_group(
    array: np.ndarray,
    group: h5py.Group,
    pixel_id: int = sitk.sitkFloat32,
) -> sitk.Image:
    image = sitk.GetImageFromArray(np.asarray(array))
    image.SetSpacing(tuple(float(v) for v in group.attrs["spacing_xyz_mm"]))
    image.SetOrigin(tuple(float(v) for v in group.attrs["origin_xyz"]))
    image.SetDirection(tuple(float(v) for v in group.attrs["direction_row_major"]))
    return sitk.Cast(image, pixel_id)


def physical_coordinates(
    coordinates_zyx: np.ndarray,
    spacing_xyz: np.ndarray,
    origin_xyz: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    coordinates_xyz = np.asarray(coordinates_zyx[:, ::-1], dtype=np.float64)
    scaled = coordinates_xyz * np.asarray(spacing_xyz, dtype=np.float64)
    return (
        np.asarray(origin_xyz, dtype=np.float64)
        + (np.asarray(direction, dtype=np.float64).reshape(3, 3) @ scaled.T).T
    )


def _label_key(value: Any) -> int:
    return -1 if value is None or pd.isna(value) else int(value)


def enumerate_components(
    mask_array: np.ndarray,
    annotation_variant: str,
    reference: sitk.Image,
    legacy_labels: list[int],
) -> list[dict[str, Any]]:
    structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
    components: list[dict[str, Any]] = []
    labels: list[int | None]
    if annotation_variant == "legacy_resampled":
        labels = [int(value) for value in legacy_labels]
    else:
        labels = [None]

    for original_label in labels:
        binary = (
            np.asarray(mask_array) == int(original_label)
            if original_label is not None
            else np.asarray(mask_array) > 0
        )
        labeled, number = ndimage.label(binary, structure=structure)
        for component_index in range(1, number + 1):
            component = labeled == component_index
            coordinates = np.argwhere(component)
            if not len(coordinates):
                continue
            centroid_xyz = tuple(float(v) for v in coordinates.mean(axis=0)[::-1])
            centroid_physical = reference.TransformContinuousIndexToPhysicalPoint(
                centroid_xyz
            )
            components.append(
                {
                    "original_mask_label": original_label,
                    "component_index_before_sort": component_index,
                    "mask": component,
                    "coordinates_zyx": coordinates.astype(np.int32),
                    "centroid_physical_xyz": np.asarray(
                        centroid_physical, dtype=np.float64
                    ),
                }
            )

    components.sort(
        key=lambda item: (
            _label_key(item["original_mask_label"]),
            *item["coordinates_zyx"].mean(axis=0),
        )
    )
    return components


def match_components_to_manifest(
    components: list[dict[str, Any]],
    native_lesions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    require(
        len(components) == len(native_lesions),
        "Native and common-grid component counts differ",
    )
    if not components:
        return []

    cost = np.full((len(components), len(native_lesions)), 1e12, dtype=np.float64)
    for common_index, component in enumerate(components):
        common_label = _label_key(component["original_mask_label"])
        common_centroid = component["centroid_physical_xyz"]
        for native_index, lesion in enumerate(native_lesions):
            native_label = _label_key(lesion.get("original_mask_label"))
            if common_label != native_label:
                continue
            native_centroid = np.asarray(
                [
                    lesion["centroid_physical_x_mm"],
                    lesion["centroid_physical_y_mm"],
                    lesion["centroid_physical_z_mm"],
                ],
                dtype=np.float64,
            )
            cost[common_index, native_index] = np.linalg.norm(
                common_centroid - native_centroid
            )

    common_indices, native_indices = linear_sum_assignment(cost)
    require(
        np.all(cost[common_indices, native_indices] < 1e11),
        "A common component could not be matched to a native lesion with the same label",
    )
    matched: list[dict[str, Any]] = []
    for common_index, native_index in zip(common_indices, native_indices):
        component = dict(components[int(common_index)])
        lesion = native_lesions[int(native_index)]
        component["lesion_id"] = str(lesion["lesion_id"])
        component["lesion_key"] = str(lesion["lesion_key"])
        component["native_centroid_distance_mm"] = float(
            cost[int(common_index), int(native_index)]
        )
        matched.append(component)
    return sorted(matched, key=lambda item: item["lesion_id"])



def partition_common_mask_by_native_centroid(
    common_array: np.ndarray,
    annotation_variant: str,
    reference: sitk.Image,
    native_lesions: list[dict[str, Any]],
    legacy_labels: list[int],
) -> list[dict[str, Any]]:
    """Partition merged common-grid foreground without duplicating voxels."""
    labels: list[int | None] = (
        [int(value) for value in legacy_labels]
        if annotation_variant == "legacy_resampled"
        else [None]
    )
    spacing = np.asarray(reference.GetSpacing(), dtype=np.float64)
    origin = np.asarray(reference.GetOrigin(), dtype=np.float64)
    direction = np.asarray(reference.GetDirection(), dtype=np.float64)
    partitioned: list[dict[str, Any]] = []
    for original_label in labels:
        label_key = _label_key(original_label)
        native_group = [
            lesion
            for lesion in native_lesions
            if _label_key(lesion.get("original_mask_label")) == label_key
        ]
        foreground = (
            np.asarray(common_array) == int(original_label)
            if original_label is not None
            else np.asarray(common_array) > 0
        )
        coordinates = np.argwhere(foreground).astype(np.int32)
        require(
            bool(native_group) == bool(len(coordinates)),
            "Native and common-grid labels differ",
        )
        if not native_group:
            continue
        points = physical_coordinates(
            coordinates, spacing, origin, direction
        ).astype(np.float64)
        centroids = np.asarray(
            [
                [
                    lesion["centroid_physical_x_mm"],
                    lesion["centroid_physical_y_mm"],
                    lesion["centroid_physical_z_mm"],
                ]
                for lesion in native_group
            ],
            dtype=np.float64,
        )
        squared_distances = (
            (points[:, None, :] - centroids[None, :, :]) ** 2
        ).sum(axis=2)
        assignment = np.argmin(squared_distances, axis=1)
        for native_index, lesion in enumerate(native_group):
            selected = coordinates[assignment == native_index]
            require(
                len(selected) > 0,
                str(lesion["lesion_key"]) + ": lesion disappeared on common grid",
            )
            mask = np.zeros(common_array.shape, dtype=bool)
            mask[selected[:, 0], selected[:, 1], selected[:, 2]] = True
            common_centroid = physical_coordinates(
                selected, spacing, origin, direction
            ).mean(axis=0)
            partitioned.append(
                {
                    "original_mask_label": original_label,
                    "mask": mask,
                    "coordinates_zyx": selected,
                    "centroid_physical_xyz": common_centroid,
                    "lesion_id": str(lesion["lesion_id"]),
                    "lesion_key": str(lesion["lesion_key"]),
                    "native_centroid_distance_mm": float(
                        np.linalg.norm(
                            common_centroid - centroids[native_index]
                        )
                    ),
                    "reconstruction_strategy": (
                        "nearest_native_centroid_partition"
                    ),
                }
            )
    require(
        len(partitioned) == len(native_lesions),
        "Common-grid partition did not preserve every native lesion",
    )
    return sorted(partitioned, key=lambda item: item["lesion_id"])


def build_radiomics_extractor(panel_config: dict[str, Any]):
    settings = {
        "normalize": bool(panel_config["normalize"]),
        "preCrop": bool(panel_config["pre_crop"]),
        "force2D": bool(panel_config["force_2d"]),
        "force2Ddimension": int(panel_config["force_2d_dimension"]),
        "kernelRadius": int(panel_config["kernel_radius_voxels"]),
        "maskedKernel": bool(panel_config["masked_kernel"]),
        "initValue": float(panel_config["init_value"]),
        "voxelBatch": int(panel_config["voxel_batch"]),
        "binWidth": float(panel_config["bin_width"]),
        "distances": [int(v) for v in panel_config["distances"]],
        "label": 1,
        "correctMask": False,
        "geometryTolerance": 1e-6,
        "additionalInfo": False,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    for feature_class, feature_names in panel_config["feature_classes"].items():
        extractor.enableFeaturesByName(**{feature_class: list(feature_names)})
    return extractor


def radiomics_feature_names(panel_config: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for feature_class, feature_names in panel_config["feature_classes"].items():
        for feature_name in feature_names:
            prefix = RADIOMICS_PREFIXES.get(feature_class, feature_class)
            names.append(f"original_{prefix}_{feature_name}")
    return names


def sample_cropped_feature_map(
    feature_image: sitk.Image,
    reference: sitk.Image,
    coordinates_zyx: np.ndarray,
) -> np.ndarray:
    require(
        np.allclose(feature_image.GetSpacing(), reference.GetSpacing(), atol=1e-6),
        "Feature-map spacing differs from the reference",
    )
    require(
        np.allclose(feature_image.GetDirection(), reference.GetDirection(), atol=1e-6),
        "Feature-map direction differs from the reference",
    )
    offset_xyz = reference.TransformPhysicalPointToIndex(feature_image.GetOrigin())
    offset_zyx = np.asarray(offset_xyz[::-1], dtype=np.int64)
    local = np.asarray(coordinates_zyx, dtype=np.int64) - offset_zyx
    feature_array = np.asarray(sitk.GetArrayFromImage(feature_image), dtype=np.float32)
    require(
        np.all(local >= 0)
        and np.all(local < np.asarray(feature_array.shape, dtype=np.int64)),
        "Lesion coordinates fall outside a cropped feature map",
    )
    return feature_array[local[:, 0], local[:, 1], local[:, 2]]


def extract_local_radiomics(
    images: dict[str, sitk.Image],
    lesion_mask: sitk.Image,
    coordinates_zyx: np.ndarray,
    panel_config: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    expected_names = radiomics_feature_names(panel_config)
    columns: list[np.ndarray] = []
    output_names: list[str] = []
    extractor = build_radiomics_extractor(panel_config)
    reference = images["t2w"]
    for modality in MODALITIES:
        result = extractor.execute(images[modality], lesion_mask, voxelBased=True)
        for feature_name in expected_names:
            require(
                feature_name in result,
                f"PyRadiomics did not return {feature_name} for {modality}",
            )
            feature_value = result[feature_name]
            require(
                isinstance(feature_value, sitk.Image),
                f"{modality}/{feature_name} is not a voxel feature map",
            )
            columns.append(
                sample_cropped_feature_map(
                    feature_value, reference, coordinates_zyx
                )
            )
            output_names.append(f"{modality}_{feature_name}")
    return np.column_stack(columns).astype(np.float32), output_names


def reconstruct_case_lesions(
    source_mask: sitk.Image,
    annotation_variant: str,
    reference: sitk.Image,
    phase4_union: np.ndarray,
    native_lesions: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    common_mask = sitk.Resample(
        source_mask,
        reference,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt16,
    )
    common_array = np.asarray(sitk.GetArrayFromImage(common_mask))
    components = enumerate_components(
        common_array,
        annotation_variant,
        reference,
        [int(v) for v in config["lesion_reconstruction"]["legacy_labels"]],
    )
    if len(components) == len(native_lesions):
        matched = match_components_to_manifest(components, native_lesions)
        for component in matched:
            component["reconstruction_strategy"] = "component_centroid_match"
    else:
        matched = partition_common_mask_by_native_centroid(
            common_array,
            annotation_variant,
            reference,
            native_lesions,
            [int(v) for v in config["lesion_reconstruction"]["legacy_labels"]],
        )
    reconstructed_union = np.zeros(common_array.shape, dtype=bool)
    for component in matched:
        require(
            not np.any(reconstructed_union & component["mask"]),
            "Common-grid components overlap",
        )
        reconstructed_union |= component["mask"]
    require(
        np.array_equal(reconstructed_union, np.asarray(phase4_union, dtype=bool)),
        "Reconstructed lesion union differs from the phase 4 lesion mask",
    )
    return matched


def process_case(
    case_record: dict[str, Any],
    native_lesions: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(
        int(config["execution"]["simpleitk_threads_per_worker"])
    )
    phase4_path = resolve_project_path(config["inputs"]["phase4_container"])
    case_id = str(case_record["case_id"])
    with h5py.File(phase4_path, "r") as container:
        group = container["cases"][case_id]
        arrays = {
            name: np.asarray(group[name])
            for name in (*MODALITIES, "lesion_mask")
        }
        geometry = {
            "spacing": np.asarray(group.attrs["spacing_xyz_mm"], dtype=np.float64),
            "origin": np.asarray(group.attrs["origin_xyz"], dtype=np.float64),
            "direction": np.asarray(
                group.attrs["direction_row_major"], dtype=np.float64
            ),
        }
        images = {
            modality: image_from_array_and_group(
                arrays[modality], group, sitk.sitkFloat32
            )
            for modality in MODALITIES
        }
        reference = images["t2w"]

    source_path = resolve_project_path(case_record["phase3_lesion_path"])
    require(source_path.is_file(), f"{case_id}: source lesion mask is missing")
    source_mask = sitk.ReadImage(str(source_path))
    lesions = reconstruct_case_lesions(
        source_mask,
        str(case_record["annotation_variant"]),
        reference,
        arrays["lesion_mask"],
        native_lesions,
        config,
    )

    spacing = geometry["spacing"]
    voxel_volume_ml = float(np.prod(spacing) / 1000.0)
    panel_a_minimum = int(
        config["eligibility"]["panel_a"]["minimum_common_grid_voxels"]
    )
    panel_b_settings = config["eligibility"]["panel_b"]
    panel_b_minimum = int(panel_b_settings["minimum_common_grid_voxels"])
    interior_minimum = int(
        panel_b_settings["minimum_interior_voxels_with_full_kernel"]
    )
    erosion_structure = np.ones(
        tuple(int(v) for v in panel_b_settings["full_kernel_shape_zyx"]),
        dtype=bool,
    )
    panel_a_names = list(config["panels"]["panel_a"]["feature_names"])
    expected_panel_b_names: list[str] | None = None
    results: list[dict[str, Any]] = []

    for component in lesions:
        lesion_started = time.perf_counter()
        mask = np.asarray(component["mask"], dtype=bool)
        coordinates = np.asarray(component["coordinates_zyx"], dtype=np.int32)
        voxel_count = int(len(coordinates))
        interior_count = int(
            ndimage.binary_erosion(
                mask, structure=erosion_structure, border_value=0
            ).sum()
        )
        panel_a_eligible = voxel_count >= panel_a_minimum
        panel_b_eligible = (
            voxel_count >= panel_b_minimum and interior_count >= interior_minimum
        )
        panel_a = np.column_stack(
            [
                np.asarray(arrays[modality], dtype=np.float32)[
                    coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
                ]
                for modality in MODALITIES
            ]
        ).astype(np.float32)
        require(
            np.isfinite(panel_a).all(),
            f"{component['lesion_key']}: non-finite Panel A values",
        )
        physical = physical_coordinates(
            coordinates,
            geometry["spacing"],
            geometry["origin"],
            geometry["direction"],
        ).astype(np.float32)

        panel_b: np.ndarray | None = None
        panel_b_names = panel_a_names.copy()
        radiomics_finite_fraction = np.nan
        if panel_b_eligible:
            lesion_image = sitk.GetImageFromArray(mask.astype(np.uint8))
            lesion_image.CopyInformation(reference)
            radiomics, radiomics_names = extract_local_radiomics(
                images,
                lesion_image,
                coordinates,
                config["panels"]["panel_b"],
            )
            panel_b_names.extend(radiomics_names)
            if expected_panel_b_names is None:
                expected_panel_b_names = panel_b_names
            require(
                expected_panel_b_names == panel_b_names,
                "Panel B feature order changed between lesions",
            )
            panel_b = np.column_stack([panel_a, radiomics]).astype(np.float32)
            radiomics_finite_fraction = float(np.isfinite(radiomics).mean())

        results.append(
            {
                "lesion_id": component["lesion_id"],
                "lesion_key": component["lesion_key"],
                "native_centroid_distance_mm": component[
                    "native_centroid_distance_mm"
                ],
                "reconstruction_strategy": component[
                    "reconstruction_strategy"
                ],
                "coordinates_zyx": coordinates,
                "physical_xyz_mm": physical,
                "panel_a": panel_a if panel_a_eligible else None,
                "panel_b": panel_b,
                "common_voxel_count": voxel_count,
                "common_volume_ml": voxel_count * voxel_volume_ml,
                "interior_voxel_count_kernel5x5": interior_count,
                "panel_a_eligible": panel_a_eligible,
                "panel_b_eligible": panel_b_eligible,
                "panel_b_radiomics_finite_fraction": radiomics_finite_fraction,
                "runtime_seconds": float(time.perf_counter() - lesion_started),
            }
        )

    return {
        "case_id": case_id,
        "cohort_id": str(case_record["cohort_id"]),
        "patient_key": str(case_record["patient_key"]),
        "protocol_role": str(case_record["protocol_role"]),
        "split_role": str(case_record["split_role"]),
        "cv_fold": case_record.get("cv_fold"),
        "annotation_variant": str(case_record["annotation_variant"]),
        "shape_zyx": tuple(int(v) for v in arrays["lesion_mask"].shape),
        "geometry": geometry,
        "panel_a_names": panel_a_names,
        "panel_b_names": expected_panel_b_names,
        "lesions": results,
        "runtime_seconds": float(time.perf_counter() - started),
    }


def write_case(
    cases_group: h5py.Group,
    result: dict[str, Any],
    compression: str,
    shuffle: bool,
) -> list[dict[str, Any]]:
    case_group = cases_group.create_group(result["case_id"], track_order=True)
    for key in (
        "case_id",
        "cohort_id",
        "patient_key",
        "protocol_role",
        "split_role",
        "annotation_variant",
    ):
        case_group.attrs[key] = result[key]
    case_group.attrs["cv_fold"] = (
        -1 if pd.isna(result["cv_fold"]) else int(result["cv_fold"])
    )
    case_group.attrs["shape_zyx"] = result["shape_zyx"]
    geometry = result["geometry"]
    case_group.attrs["spacing_xyz_mm"] = geometry["spacing"]
    case_group.attrs["origin_xyz"] = geometry["origin"]
    case_group.attrs["direction_row_major"] = geometry["direction"]
    lesions_group = case_group.create_group("lesions", track_order=True)
    rows: list[dict[str, Any]] = []
    for lesion in sorted(result["lesions"], key=lambda item: item["lesion_id"]):
        group = lesions_group.create_group(lesion["lesion_id"], track_order=True)
        for key in (
            "lesion_key",
            "reconstruction_strategy",
            "native_centroid_distance_mm",
            "common_voxel_count",
            "common_volume_ml",
            "interior_voxel_count_kernel5x5",
            "panel_a_eligible",
            "panel_b_eligible",
            "panel_b_radiomics_finite_fraction",
        ):
            group.attrs[key] = lesion[key]
        dataset_options = {
            "compression": compression,
            "shuffle": shuffle,
        }
        group.create_dataset(
            "index_zyx", data=lesion["coordinates_zyx"], **dataset_options
        )
        group.create_dataset(
            "physical_xyz_mm", data=lesion["physical_xyz_mm"], **dataset_options
        )
        if lesion["panel_a"] is not None:
            group.create_dataset(
                "panel_a_features", data=lesion["panel_a"], **dataset_options
            )
        if lesion["panel_b"] is not None:
            group.create_dataset(
                "panel_b_features", data=lesion["panel_b"], **dataset_options
            )
        rows.append(
            {
                "case_id": result["case_id"],
                "cohort_id": result["cohort_id"],
                "patient_key": result["patient_key"],
                "protocol_role": result["protocol_role"],
                "split_role": result["split_role"],
                "cv_fold": result["cv_fold"],
                "annotation_variant": result["annotation_variant"],
                "lesion_id": lesion["lesion_id"],
                "lesion_key": lesion["lesion_key"],
                "reconstruction_strategy": lesion[
                    "reconstruction_strategy"
                ],
                "common_voxel_count": lesion["common_voxel_count"],
                "common_volume_ml": lesion["common_volume_ml"],
                "interior_voxel_count_kernel5x5": lesion[
                    "interior_voxel_count_kernel5x5"
                ],
                "native_centroid_distance_mm": lesion[
                    "native_centroid_distance_mm"
                ],
                "panel_a_eligible": lesion["panel_a_eligible"],
                "panel_b_eligible": lesion["panel_b_eligible"],
                "panel_a_row_count": (
                    0 if lesion["panel_a"] is None else len(lesion["panel_a"])
                ),
                "panel_b_row_count": (
                    0 if lesion["panel_b"] is None else len(lesion["panel_b"])
                ),
                "panel_b_radiomics_finite_fraction": lesion[
                    "panel_b_radiomics_finite_fraction"
                ],
                "runtime_seconds": lesion["runtime_seconds"],
            }
        )
    return rows


def choose_qc_lesions(metrics: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    eligible = metrics.loc[metrics["panel_b_eligible"].astype(bool)].copy()
    selected: list[str] = []
    for case_id in config["quality_control"]["always_include_cases"]:
        candidates = eligible.loc[eligible["case_id"].eq(case_id)]
        if len(candidates):
            selected.append(str(candidates.iloc[0]["lesion_key"]))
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


def render_qc_pdf(
    output_path: Path,
    panel_path: Path,
    phase4_path: Path,
    lesion_keys: list[str],
    panel_b_names: list[str],
) -> None:
    name_to_index = {name: index for index, name in enumerate(panel_b_names)}
    map_names = [
        "t2w_original_firstorder_Mean",
        "t2w_original_glcm_Contrast",
        "t2w_original_ngtdm_Coarseness",
    ]
    with (
        PdfPages(output_path) as pdf,
        h5py.File(panel_path, "r") as panels,
        h5py.File(phase4_path, "r") as phase4,
    ):
        for lesion_key in lesion_keys:
            case_id, lesion_id = lesion_key.rsplit("__", 1)
            lesion_group = panels["cases"][case_id]["lesions"][lesion_id]
            coordinates = np.asarray(lesion_group["index_zyx"], dtype=np.int32)
            panel_b = np.asarray(lesion_group["panel_b_features"], dtype=np.float32)
            shape = tuple(int(v) for v in panels["cases"][case_id].attrs["shape_zyx"])
            lesion = np.zeros(shape, dtype=bool)
            lesion[coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]] = True
            z_counts = lesion.sum(axis=(1, 2))
            z = int(np.argmax(z_counts))
            phase4_group = phase4["cases"][case_id]

            figure, axes = plt.subplots(2, 3, figsize=(12, 8))
            for column, modality in enumerate(MODALITIES):
                image = np.asarray(phase4_group[modality], dtype=np.float32)
                axes[0, column].imshow(
                    image[z], cmap="gray", origin="lower", vmin=-3, vmax=3
                )
                axes[0, column].contour(
                    lesion[z].astype(float), [0.5], colors=["red"], linewidths=0.8
                )
                axes[0, column].set_title(f"{modality.upper()} normalizada")
                axes[0, column].axis("off")

            for column, feature_name in enumerate(map_names):
                feature_volume = np.full(shape, np.nan, dtype=np.float32)
                feature_volume[
                    coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
                ] = panel_b[:, name_to_index[feature_name]]
                axes[1, column].imshow(
                    np.asarray(phase4_group["t2w"])[z],
                    cmap="gray",
                    origin="lower",
                    vmin=-3,
                    vmax=3,
                )
                axes[1, column].imshow(
                    feature_volume[z], cmap="turbo", origin="lower", alpha=0.75
                )
                axes[1, column].contour(
                    lesion[z].astype(float), [0.5], colors=["white"], linewidths=0.6
                )
                axes[1, column].set_title(feature_name.replace("t2w_original_", ""))
                axes[1, column].axis("off")
            figure.suptitle(f"{lesion_key} · z={z}")
            figure.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(figure, dpi=140)
            plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-pdf", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    setVerbosity(logging.ERROR)

    phase4_path = resolve_project_path(config["inputs"]["phase4_container"])
    phase4_summary_path = resolve_project_path(config["inputs"]["phase4_summary"])
    phase3_metrics_path = resolve_project_path(
        config["inputs"]["phase3_registration_metrics"]
    )
    case_manifest_path = resolve_project_path(config["inputs"]["case_manifest"])
    lesion_manifest_path = resolve_project_path(config["inputs"]["lesion_manifest"])
    require(phase4_path.is_file(), "Phase 4 HDF5 is missing")
    phase4_summary = json.loads(phase4_summary_path.read_text(encoding="utf-8"))
    require(phase4_summary["status"] == "PASS", "Phase 4 did not pass validation")

    case_manifest = pd.read_csv(case_manifest_path)
    lesion_manifest = pd.read_csv(lesion_manifest_path)
    phase3_metrics = pd.read_csv(phase3_metrics_path)
    with h5py.File(phase4_path, "r") as phase4:
        require(bool(phase4.attrs["complete"]), "Phase 4 HDF5 is incomplete")
        require(
            phase4.attrs["protocol_id"]
            == config["protocol"]["required_phase4_protocol"],
            "Unexpected phase 4 protocol",
        )
        available_case_ids = set(str(v) for v in phase4["cases"].keys())

    selected = case_manifest.loc[
        case_manifest["case_id"].isin(available_case_ids)
    ].sort_values("case_id")
    phase3_labels = phase3_metrics.loc[
        phase3_metrics["case_id"].isin(available_case_ids),
        ["case_id", "success", "output_lesion_path"],
    ].copy()
    require(phase3_labels["case_id"].is_unique, "Duplicate phase 3 case IDs")
    require(
        phase3_labels["success"].astype(bool).all(),
        "A phase 3 label source is not successful",
    )
    selected = selected.merge(
        phase3_labels[["case_id", "output_lesion_path"]],
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    selected = selected.rename(
        columns={"output_lesion_path": "phase3_lesion_path"}
    )
    require(
        selected["phase3_lesion_path"].notna().all(),
        "A selected case has no frozen phase 3 lesion mask",
    )
    require(
        "locked_test" not in set(selected["split_role"]),
        "Locked test leaked into phase 5",
    )
    if args.case_id:
        requested = set(args.case_id)
        require(
            requested.issubset(available_case_ids),
            f"Unknown requested cases: {sorted(requested - available_case_ids)}",
        )
        selected = selected.loc[selected["case_id"].isin(requested)]
    if args.max_cases is not None:
        require(args.max_cases > 0, "--max-cases must be positive")
        selected = selected.head(args.max_cases)
    require(len(selected) > 0, "No cases selected")

    full_scope = len(selected) == int(config["inputs"]["required_case_count"]) and not (
        args.case_id or args.max_cases
    )
    run_scope = "full" if full_scope else "subset"
    native_columns = [
        "case_id",
        "lesion_id",
        "lesion_key",
        "original_mask_label",
        "centroid_physical_x_mm",
        "centroid_physical_y_mm",
        "centroid_physical_z_mm",
    ]
    native_by_case = {
        str(case_id): group.sort_values("lesion_id").to_dict(orient="records")
        for case_id, group in lesion_manifest.loc[
            lesion_manifest["case_id"].isin(selected["case_id"]), native_columns
        ].groupby("case_id")
    }
    require(
        set(selected["case_id"]) == set(native_by_case),
        "A selected case has no native lesion manifest row",
    )

    output_directory = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_project_path(config["storage"]["output_directory"])
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    target_paths = {
        "container": output_directory / config["storage"]["container"],
        "metrics": output_directory / config["storage"]["lesion_metrics"],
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
        tempfile.mkdtemp(prefix=".phase5_", dir=output_directory)
    )
    temporary_paths = {
        name: temporary_directory / target.name
        for name, target in target_paths.items()
    }
    workers = int(args.workers or config["execution"]["workers"])
    workers = max(1, workers)
    started = time.perf_counter()
    try:
        case_columns = [
            "case_id",
            "cohort_id",
            "patient_key",
            "protocol_role",
            "split_role",
            "cv_fold",
            "annotation_variant",
            "phase3_lesion_path",
        ]
        records = selected[case_columns].to_dict(orient="records")
        results: list[dict[str, Any]] = []
        if workers == 1:
            for index, record in enumerate(records, start=1):
                result = process_case(
                    record, native_by_case[str(record["case_id"])], config
                )
                results.append(result)
                print(
                    f"[{index:03d}/{len(records):03d}] {result['case_id']} "
                    f"{result['runtime_seconds']:.1f}s",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        process_case,
                        record,
                        native_by_case[str(record["case_id"])],
                        config,
                    ): str(record["case_id"])
                    for record in records
                }
                for index, future in enumerate(as_completed(futures), start=1):
                    result = future.result()
                    results.append(result)
                    print(
                        f"[{index:03d}/{len(records):03d}] {result['case_id']} "
                        f"{result['runtime_seconds']:.1f}s",
                        flush=True,
                    )
        results.sort(key=lambda item: item["case_id"])
        panel_a_names = list(config["panels"]["panel_a"]["feature_names"])
        configured_radiomics = [
            f"{modality}_{name}"
            for modality in MODALITIES
            for name in radiomics_feature_names(config["panels"]["panel_b"])
        ]
        panel_b_names = panel_a_names + configured_radiomics
        metric_rows: list[dict[str, Any]] = []
        with h5py.File(temporary_paths["container"], "w", track_order=True) as output:
            output.attrs["protocol_id"] = config["protocol"]["id"]
            output.attrs["parent_protocol"] = config["protocol"]["parent_protocol"]
            output.attrs["config_sha256"] = sha256_file(config_path)
            output.attrs["phase4_container_sha256"] = sha256_file(phase4_path)
            output.attrs["phase4_protocol_id"] = phase4_summary["protocol_id"]
            output.attrs["run_scope"] = run_scope
            output.attrs["outcomes_used"] = False
            output.attrs["clinical_variables_used"] = False
            output.attrs["panel_a_feature_names_json"] = json.dumps(panel_a_names)
            output.attrs["panel_b_feature_names_json"] = json.dumps(panel_b_names)
            output.attrs["complete"] = False
            cases_group = output.create_group("cases", track_order=True)
            for result in results:
                metric_rows.extend(
                    write_case(
                        cases_group,
                        result,
                        str(config["storage"]["compression"]),
                        bool(config["storage"]["shuffle"]),
                    )
                )
            output.attrs["case_count"] = len(results)
            output.attrs["lesion_count"] = len(metric_rows)
            output.attrs["complete"] = True
            output.flush()

        metrics = pd.DataFrame(metric_rows).sort_values(
            ["case_id", "lesion_id"]
        )
        metrics.to_csv(temporary_paths["metrics"], index=False)
        finite_eligible = metrics.loc[metrics["panel_b_eligible"].astype(bool)]
        finite_minimum = float(
            config["quality_control"][
                "require_panel_b_radiomics_finite_fraction_minimum"
            ]
        )
        require(
            (
                finite_eligible["panel_b_radiomics_finite_fraction"]
                >= finite_minimum
            ).all(),
            "A Panel B lesion has excessive non-finite radiomics",
        )
        summary = {
            "status": "PASS" if full_scope else "PASS_SUBSET",
            "protocol_id": config["protocol"]["id"],
            "run_scope": run_scope,
            "outcomes_used": False,
            "clinical_variables_used": False,
            "locked_test_processed": False,
            "case_count": int(len(results)),
            "development_case_count": int(
                selected["split_role"].eq("development").sum()
            ),
            "external_technical_case_count": int(
                selected["split_role"].eq("external_technical").sum()
            ),
            "lesion_count": int(len(metrics)),
            "panel_a_eligible_lesion_count": int(
                metrics["panel_a_eligible"].sum()
            ),
            "panel_b_eligible_lesion_count": int(
                metrics["panel_b_eligible"].sum()
            ),
            "panel_a_voxel_row_count": int(metrics["panel_a_row_count"].sum()),
            "panel_b_voxel_row_count": int(metrics["panel_b_row_count"].sum()),
            "panel_a_feature_count": len(panel_a_names),
            "panel_b_feature_count": len(panel_b_names),
            "panel_b_radiomics_feature_count": len(configured_radiomics),
            "panel_b_radiomics_minimum_finite_fraction": float(
                finite_eligible["panel_b_radiomics_finite_fraction"].min()
            )
            if len(finite_eligible)
            else None,
            "component_union_matches_phase4": True,
            "lesion_ids_preserved_from_native_manifest": True,
            "nearest_centroid_partition_lesion_count": int(
                metrics["reconstruction_strategy"]
                .eq("nearest_native_centroid_partition")
                .sum()
            ),
            "nearest_centroid_partition_case_count": int(
                metrics.loc[
                    metrics["reconstruction_strategy"].eq(
                        "nearest_native_centroid_partition"
                    ),
                    "case_id",
                ].nunique()
            ),
            "config_sha256": sha256_file(config_path),
            "phase4_container_sha256": sha256_file(phase4_path),
            "runtime_seconds": float(time.perf_counter() - started),
            "storage_design": "one_hdf5_container",
            "filesystem_output_count": 3 if args.skip_pdf else 4,
        }
        if not args.skip_pdf:
            qc_lesions = choose_qc_lesions(metrics, config)
            render_qc_pdf(
                temporary_paths["qc_report"],
                temporary_paths["container"],
                phase4_path,
                qc_lesions,
                panel_b_names,
            )
            summary["qc_lesion_keys"] = qc_lesions
            summary["qc_page_count"] = len(qc_lesions)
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
