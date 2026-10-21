#!/usr/bin/env python3
"""Compute geometry, intensity, field-of-view, and mask QC metrics."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from scipy import ndimage
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "habitats" / "protocol_v1.yaml"
DEFAULT_DATA_ROOT = Path(os.environ.get("PICAI_DATA_ROOT", "/projects/ceib/data_picai"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.10g")
    os.replace(temporary, path)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def joined(values: tuple[Any, ...] | list[Any] | np.ndarray) -> str:
    return ";".join(f"{float(value):.10g}" for value in values)


def geometry_equal(first: sitk.Image, second: sitk.Image, tolerance: float = 1e-4) -> bool:
    """Test native geometry equivalence allowing only serialization round-off.

    PI-CAI masks are NIfTI while the corresponding T2W image is MHA. Their
    origins can differ by about 2e-6 mm solely because of header precision, so a
    1e-4 mm absolute tolerance is used here. The registered common grid remains
    subject to exact equality in the later pipeline stage.
    """
    return (
        first.GetDimension() == second.GetDimension()
        and first.GetSize() == second.GetSize()
        and np.allclose(first.GetSpacing(), second.GetSpacing(), atol=tolerance, rtol=0)
        and np.allclose(first.GetOrigin(), second.GetOrigin(), atol=tolerance, rtol=0)
        and np.allclose(first.GetDirection(), second.GetDirection(), atol=tolerance, rtol=0)
    )


def physical_coverage_fraction(mask: sitk.Image, target: sitk.Image) -> float:
    """Fraction of positive mask-voxel centers inside a target image FOV."""

    mask_array = sitk.GetArrayViewFromImage(mask)
    coordinates_zyx = np.argwhere(mask_array > 0)
    if not len(coordinates_zyx):
        return float("nan")
    indices_xyz = coordinates_zyx[:, ::-1].astype(np.float64)
    mask_spacing = np.asarray(mask.GetSpacing(), dtype=np.float64)
    mask_direction = np.asarray(mask.GetDirection(), dtype=np.float64).reshape(3, 3)
    mask_origin = np.asarray(mask.GetOrigin(), dtype=np.float64)
    physical = mask_origin + (indices_xyz * mask_spacing) @ mask_direction.T

    target_origin = np.asarray(target.GetOrigin(), dtype=np.float64)
    target_direction = np.asarray(target.GetDirection(), dtype=np.float64).reshape(3, 3)
    target_spacing = np.asarray(target.GetSpacing(), dtype=np.float64)
    target_indices = ((physical - target_origin) @ np.linalg.inv(target_direction).T) / target_spacing
    target_size = np.asarray(target.GetSize(), dtype=np.float64)
    inside = np.all(
        (target_indices >= -0.5) & (target_indices <= target_size - 0.5),
        axis=1,
    )
    return float(inside.mean())


def containment_fractions(lesion: sitk.Image, gland: sitk.Image) -> tuple[float, float]:
    """Return exact and within-3-mm gland containment fractions."""

    if not geometry_equal(lesion, gland):
        gland = sitk.Resample(
            gland,
            lesion,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
    lesion_array = sitk.GetArrayFromImage(lesion) > 0
    gland_array = sitk.GetArrayFromImage(gland) > 0
    lesion_count = int(lesion_array.sum())
    if lesion_count == 0:
        return float("nan"), float("nan")
    exact = float((lesion_array & gland_array).sum() / lesion_count)
    sampling_zyx = tuple(float(value) for value in lesion.GetSpacing()[::-1])
    distance_outside = ndimage.distance_transform_edt(~gland_array, sampling=sampling_zyx)
    gland_with_tolerance = gland_array | (distance_outside <= 3.0)
    tolerant = float((lesion_array & gland_with_tolerance).sum() / lesion_count)
    return exact, tolerant


def intensity_statistics(array: np.ndarray, roi: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(array).reshape(-1)
    finite_all = np.isfinite(flat)
    selected = np.asarray(array)[roi]
    finite_selected = selected[np.isfinite(selected)]
    result: dict[str, Any] = {
        "voxel_count": int(flat.size),
        "finite_fraction": float(finite_all.mean()) if flat.size else float("nan"),
        "nan_count": int(np.isnan(flat).sum()),
        "inf_count": int(np.isinf(flat).sum()),
        "zero_fraction": float((flat[finite_all] == 0).mean()) if finite_all.any() else float("nan"),
        "negative_fraction": float((flat[finite_all] < 0).mean()) if finite_all.any() else float("nan"),
        "roi_voxel_count": int(selected.size),
        "roi_finite_fraction": (
            float(np.isfinite(selected).mean()) if selected.size else float("nan")
        ),
    }
    if not len(finite_selected):
        for name in ["min", "p005", "p01", "p50", "p99", "p995", "max", "mean", "std"]:
            result[f"roi_{name}"] = float("nan")
        result["roi_nonpositive_fraction"] = float("nan")
        result["roi_robust_range"] = float("nan")
        return result
    percentiles = np.percentile(finite_selected, [0.5, 1, 50, 99, 99.5])
    result.update(
        {
            "roi_min": float(finite_selected.min()),
            "roi_p005": float(percentiles[0]),
            "roi_p01": float(percentiles[1]),
            "roi_p50": float(percentiles[2]),
            "roi_p99": float(percentiles[3]),
            "roi_p995": float(percentiles[4]),
            "roi_max": float(finite_selected.max()),
            "roi_mean": float(finite_selected.mean()),
            "roi_std": float(finite_selected.std()),
            "roi_nonpositive_fraction": float((finite_selected <= 0).mean()),
            "roi_robust_range": float(percentiles[4] - percentiles[0]),
        }
    )
    return result


def image_metrics(
    case: dict[str, Any],
    modality: str,
    image: sitk.Image,
    image_path: str,
    gland: sitk.Image | None,
) -> dict[str, Any]:
    array = sitk.GetArrayFromImage(image)
    if gland is not None:
        gland_on_image = sitk.Resample(
            gland,
            image,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        roi = sitk.GetArrayFromImage(gland_on_image) > 0
        roi_source = "whole_gland_physical_resample"
    else:
        roi = np.isfinite(array) & (array != 0)
        if not roi.any():
            roi = np.isfinite(array)
        roi_source = "nonzero_image"

    direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
    identity_error = float(np.max(np.abs(direction.T @ direction - np.eye(3))))
    row: dict[str, Any] = {
        "cohort_id": case["cohort_id"],
        "patient_key": case["patient_key"],
        "case_id": case["case_id"],
        "protocol_role": case["protocol_role"],
        "split_role": case["split_role"],
        "cv_fold": case.get("cv_fold"),
        "annotation_variant": case["annotation_variant"],
        "modality": modality,
        "image_path": image_path,
        "pixel_type": image.GetPixelIDTypeAsString(),
        "size_x": int(image.GetSize()[0]),
        "size_y": int(image.GetSize()[1]),
        "size_z": int(image.GetSize()[2]),
        "spacing_x_mm": float(image.GetSpacing()[0]),
        "spacing_y_mm": float(image.GetSpacing()[1]),
        "spacing_z_mm": float(image.GetSpacing()[2]),
        "origin": joined(image.GetOrigin()),
        "direction": joined(image.GetDirection()),
        "direction_determinant": float(np.linalg.det(direction)),
        "direction_orthonormal_max_error": identity_error,
        "orientation_code": sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
            image.GetDirection()
        ),
        "fov_x_mm": float(image.GetSize()[0] * image.GetSpacing()[0]),
        "fov_y_mm": float(image.GetSize()[1] * image.GetSpacing()[1]),
        "fov_z_mm": float(image.GetSize()[2] * image.GetSpacing()[2]),
        "roi_source": roi_source,
    }
    row.update(intensity_statistics(array, roi))
    return row


def inspect_case(case: dict[str, Any], data_root: str) -> dict[str, Any]:
    root = Path(data_root)
    case_row: dict[str, Any] = {
        "cohort_id": case["cohort_id"],
        "patient_key": case["patient_key"],
        "case_id": case["case_id"],
        "protocol_role": case["protocol_role"],
        "split_role": case["split_role"],
        "cv_fold": case.get("cv_fold"),
        "annotation_variant": case["annotation_variant"],
        "read_ok": False,
        "error": "",
    }
    image_rows: list[dict[str, Any]] = []
    try:
        images: dict[str, sitk.Image] = {}
        for modality, field in [("t2w", "t2w_path"), ("adc", "adc_path"), ("hbv", "hbv_path")]:
            images[modality] = sitk.ReadImage(str(root / str(case[field])))
            if images[modality].GetDimension() != 3:
                raise ValueError(f"{modality} is not 3D")
        lesion = sitk.ReadImage(str(root / str(case["lesion_mask_path"])))
        gland = None
        if pd.notna(case.get("whole_gland_path")) and str(case.get("whole_gland_path")).strip():
            gland = sitk.ReadImage(str(root / str(case["whole_gland_path"])))
        zonal = None
        if pd.notna(case.get("zonal_path")) and str(case.get("zonal_path")).strip():
            zonal = sitk.ReadImage(str(root / str(case["zonal_path"])))

        for modality, field in [("t2w", "t2w_path"), ("adc", "adc_path"), ("hbv", "hbv_path")]:
            image_rows.append(
                image_metrics(case, modality, images[modality], str(case[field]), gland)
            )

        lesion_array = sitk.GetArrayFromImage(lesion) > 0
        lesion_voxels = int(lesion_array.sum())
        lesion_volume_ml = lesion_voxels * float(np.prod(lesion.GetSpacing())) / 1000.0
        case_row.update(
            {
                "read_ok": True,
                "t2w_adc_geometry_equal": geometry_equal(images["t2w"], images["adc"]),
                "t2w_hbv_geometry_equal": geometry_equal(images["t2w"], images["hbv"]),
                "adc_hbv_geometry_equal": geometry_equal(images["adc"], images["hbv"]),
                "lesion_t2w_geometry_equal": geometry_equal(lesion, images["t2w"]),
                "lesion_adc_geometry_equal": geometry_equal(lesion, images["adc"]),
                "lesion_hbv_geometry_equal": geometry_equal(lesion, images["hbv"]),
                "whole_gland_available": gland is not None,
                "whole_gland_t2w_geometry_equal": (
                    geometry_equal(gland, images["t2w"]) if gland is not None else pd.NA
                ),
                "zonal_available": zonal is not None,
                "zonal_t2w_geometry_equal": (
                    geometry_equal(zonal, images["t2w"]) if zonal is not None else pd.NA
                ),
                "lesion_voxel_count_native": lesion_voxels,
                "lesion_volume_ml_native": lesion_volume_ml,
                "lesion_inside_t2w_fov_fraction": physical_coverage_fraction(
                    lesion, images["t2w"]
                ),
                "lesion_inside_adc_fov_fraction": physical_coverage_fraction(
                    lesion, images["adc"]
                ),
                "lesion_inside_hbv_fov_fraction": physical_coverage_fraction(
                    lesion, images["hbv"]
                ),
            }
        )
        if gland is not None:
            gland_array = sitk.GetArrayFromImage(gland) > 0
            gland_voxels = int(gland_array.sum())
            exact, tolerant = containment_fractions(lesion, gland)
            case_row.update(
                {
                    "whole_gland_voxel_count_native": gland_voxels,
                    "whole_gland_volume_ml_native": (
                        gland_voxels * float(np.prod(gland.GetSpacing())) / 1000.0
                    ),
                    "lesion_inside_gland_fraction": exact,
                    "lesion_inside_gland_or_3mm_fraction": tolerant,
                    "gland_inside_adc_fov_fraction": physical_coverage_fraction(
                        gland, images["adc"]
                    ),
                    "gland_inside_hbv_fov_fraction": physical_coverage_fraction(
                        gland, images["hbv"]
                    ),
                }
            )
        else:
            for name in [
                "whole_gland_voxel_count_native",
                "whole_gland_volume_ml_native",
                "lesion_inside_gland_fraction",
                "lesion_inside_gland_or_3mm_fraction",
                "gland_inside_adc_fov_fraction",
                "gland_inside_hbv_fov_fraction",
            ]:
                case_row[name] = pd.NA
        return {"case": case_row, "images": image_rows}
    except Exception as exc:
        case_row["error"] = f"{type(exc).__name__}: {exc}"
        return {"case": case_row, "images": image_rows}


def main() -> None:
    args = parse_args()
    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    protocol_id = protocol["protocol"]["id"]
    phase1_dir = PROJECT_ROOT / "artifacts" / "habitats" / protocol_id
    case_manifest = args.case_manifest or phase1_dir / "case_manifest.csv"
    output_dir = args.output_dir or phase1_dir / "phase2_qc"
    case_output = output_dir / "case_qc_metrics.csv"
    image_output = output_dir / "image_qc_metrics.csv"
    if (case_output.exists() or image_output.exists()) and not args.overwrite:
        raise FileExistsError(f"Refusing to replace {output_dir}; pass --overwrite")

    cases = pd.read_csv(case_manifest)
    selected = cases.loc[
        cases["metadata_eligible"].astype(bool)
        & cases["protocol_role"].isin(["primary", "external_technical"])
    ].copy()
    records = selected.to_dict(orient="records")
    case_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = [executor.submit(inspect_case, record, str(args.data_root)) for record in records]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Phase-2 QC"):
            result = future.result()
            case_rows.append(result["case"])
            image_rows.extend(result["images"])

    case_frame = pd.DataFrame.from_records(case_rows).sort_values("case_id").reset_index(drop=True)
    image_frame = (
        pd.DataFrame.from_records(image_rows)
        .sort_values(["case_id", "modality"])
        .reset_index(drop=True)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(case_frame, case_output)
    atomic_csv(image_frame, image_output)
    errors = case_frame.loc[~case_frame["read_ok"].astype(bool)].copy()
    atomic_csv(errors, output_dir / "read_errors.csv")

    summary = {
        "protocol_id": protocol_id,
        "protocol_version": protocol["protocol"]["version"],
        "data_root": str(args.data_root.resolve()),
        "selected_case_count": int(len(selected)),
        "case_metrics_count": int(len(case_frame)),
        "image_metrics_count": int(len(image_frame)),
        "read_ok_case_count": int(case_frame["read_ok"].astype(bool).sum()),
        "read_error_count": int(len(errors)),
        "primary_with_whole_gland_count": int(
            case_frame.loc[case_frame["protocol_role"].eq("primary"), "whole_gland_available"]
            .astype(bool)
            .sum()
        ),
        "note": "No thresholds or outcome-based decisions are applied in this metrics stage.",
    }
    atomic_json(summary, output_dir / "metrics_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
