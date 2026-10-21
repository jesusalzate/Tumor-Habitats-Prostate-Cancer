#!/usr/bin/env python3
"""Inspect positive masks and enumerate lesion connected components."""

from __future__ import annotations

import argparse
import hashlib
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _join(values: tuple[Any, ...] | list[Any]) -> str:
    return ";".join(f"{float(value):.10g}" for value in values)


def _component_rows(
    image: sitk.Image,
    binary: np.ndarray,
    original_label: int | None,
) -> list[dict[str, Any]]:
    structure = ndimage.generate_binary_structure(rank=3, connectivity=3)
    labeled, number = ndimage.label(binary, structure=structure)
    rows: list[dict[str, Any]] = []
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    voxel_volume_ml = float(np.prod(spacing) / 1000.0)
    full_kernel_structure = np.ones((1, 5, 5), dtype=bool)

    for component_index in range(1, number + 1):
        component = labeled == component_index
        coordinates_zyx = np.argwhere(component)
        if not len(coordinates_zyx):
            continue
        minimum_zyx = coordinates_zyx.min(axis=0)
        maximum_zyx = coordinates_zyx.max(axis=0)
        centroid_zyx = coordinates_zyx.mean(axis=0)
        centroid_xyz = tuple(float(v) for v in centroid_zyx[::-1])
        centroid_physical = image.TransformContinuousIndexToPhysicalPoint(centroid_xyz)
        interior = ndimage.binary_erosion(
            component,
            structure=full_kernel_structure,
            border_value=0,
        )
        voxel_count = int(component.sum())
        rows.append(
            {
                "original_mask_label": original_label,
                "component_index_before_sort": component_index,
                "voxel_count_native": voxel_count,
                "volume_ml_native": voxel_count * voxel_volume_ml,
                "interior_voxel_count_kernel5x5": int(interior.sum()),
                "centroid_index_x": centroid_xyz[0],
                "centroid_index_y": centroid_xyz[1],
                "centroid_index_z": centroid_xyz[2],
                "centroid_physical_x_mm": centroid_physical[0],
                "centroid_physical_y_mm": centroid_physical[1],
                "centroid_physical_z_mm": centroid_physical[2],
                "bbox_min_x": int(minimum_zyx[2]),
                "bbox_min_y": int(minimum_zyx[1]),
                "bbox_min_z": int(minimum_zyx[0]),
                "bbox_max_x": int(maximum_zyx[2]),
                "bbox_max_y": int(maximum_zyx[1]),
                "bbox_max_z": int(maximum_zyx[0]),
            }
        )
    return rows


def inspect_case(record: dict[str, Any], data_root: str) -> dict[str, Any]:
    relative_path = str(record["lesion_mask_path"])
    mask_path = Path(data_root) / relative_path
    base_qc: dict[str, Any] = {
        "case_id": record["case_id"],
        "patient_key": record["patient_key"],
        "protocol_role": record["protocol_role"],
        "annotation_source": record["annotation_source"],
        "annotation_variant": record["annotation_variant"],
        "mask_path": relative_path,
        "mask_exists": mask_path.is_file(),
        "mask_read_ok": False,
        "mask_nonempty": False,
        "lesion_count": 0,
        "unsupported_positive_labels": "",
        "error": "",
    }
    if not mask_path.is_file():
        base_qc["error"] = "mask_file_missing"
        return {"lesions": [], "qc": base_qc}

    try:
        image = sitk.ReadImage(str(mask_path))
        if image.GetDimension() != 3:
            raise ValueError(f"Expected 3D mask, got {image.GetDimension()}D")
        array = sitk.GetArrayFromImage(image)
        observed_labels = sorted(int(value) for value in np.unique(array) if value > 0)
        base_qc.update(
            {
                "mask_read_ok": True,
                "mask_nonempty": bool(observed_labels),
                "mask_sha256": sha256_file(mask_path),
                "mask_size": ";".join(str(int(v)) for v in image.GetSize()),
                "mask_spacing": _join(image.GetSpacing()),
                "mask_origin": _join(image.GetOrigin()),
                "mask_direction": _join(image.GetDirection()),
                "observed_positive_labels": ";".join(str(v) for v in observed_labels),
            }
        )
        if not observed_labels:
            base_qc["error"] = "empty_mask"
            return {"lesions": [], "qc": base_qc}

        component_rows: list[dict[str, Any]] = []
        variant = str(record["annotation_variant"])
        if variant == "legacy_resampled":
            supported = [value for value in observed_labels if value in {2, 3, 4, 5}]
            unsupported = [value for value in observed_labels if value not in {2, 3, 4, 5}]
            base_qc["unsupported_positive_labels"] = ";".join(str(v) for v in unsupported)
            for label_value in supported:
                component_rows.extend(_component_rows(image, array == label_value, label_value))
        else:
            component_rows.extend(_component_rows(image, array > 0, None))

        component_rows.sort(
            key=lambda row: (
                -1 if row["original_mask_label"] is None else row["original_mask_label"],
                row["centroid_index_z"],
                row["centroid_index_y"],
                row["centroid_index_x"],
            )
        )
        lesions: list[dict[str, Any]] = []
        for lesion_number, component in enumerate(component_rows, start=1):
            lesion_id = f"L{lesion_number:03d}"
            voxel_count = int(component["voxel_count_native"])
            interior_count = int(component["interior_voxel_count_kernel5x5"])
            lesion = {
                "cohort_id": record["cohort_id"],
                "patient_id": record["patient_id"],
                "study_id": record["study_id"],
                "patient_key": record["patient_key"],
                "case_id": record["case_id"],
                "lesion_id": lesion_id,
                "lesion_key": f"{record['case_id']}__{lesion_id}",
                "protocol_role": record["protocol_role"],
                "split_role": record["split_role"],
                "cv_fold": record.get("cv_fold"),
                "annotation_source": record["annotation_source"],
                "annotation_variant": variant,
                "mask_encoding": record["mask_encoding"],
                "lesion_mask_path": relative_path,
                "case_ISUP": record.get("case_ISUP"),
                "lesion_ISUP": component["original_mask_label"],
                "aggressive_csPCa": record.get("aggressive_csPCa"),
                "primary_voxel_eligible_native_proxy": voxel_count >= 20,
                "texture_eligible_native_proxy": voxel_count >= 64
                and interior_count >= 16,
            }
            lesion.update(component)
            lesions.append(lesion)

        base_qc["lesion_count"] = len(lesions)
        if not lesions:
            base_qc["error"] = "no_supported_lesion_components"
        return {"lesions": lesions, "qc": base_qc}
    except Exception as exc:  # preserve the case and report a structured failure
        base_qc["error"] = f"{type(exc).__name__}: {exc}"
        return {"lesions": [], "qc": base_qc}


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    protocol_id = config["protocol"]["id"]
    output_dir = args.output_dir or PROJECT_ROOT / "artifacts" / "habitats" / protocol_id
    case_manifest_path = args.case_manifest or output_dir / "case_manifest.csv"
    lesion_manifest_path = output_dir / "lesion_manifest.csv"
    if lesion_manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to replace {lesion_manifest_path}; pass --overwrite before test access"
        )

    cases = pd.read_csv(case_manifest_path)
    required_columns = {
        "case_id",
        "patient_key",
        "protocol_role",
        "annotation_variant",
        "lesion_mask_path",
    }
    missing_columns = sorted(required_columns - set(cases.columns))
    if missing_columns:
        raise ValueError(f"Case manifest is missing columns: {missing_columns}")

    selected = cases.loc[
        cases["metadata_eligible"].astype(bool)
        & cases["protocol_role"].isin(["primary", "external_technical"])
    ].copy()
    records = selected.to_dict(orient="records")
    lesions: list[dict[str, Any]] = []
    qc_rows: list[dict[str, Any]] = []

    workers = max(1, int(args.workers))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(inspect_case, record, str(args.data_root)): record["case_id"]
            for record in records
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Masks"):
            result = future.result()
            lesions.extend(result["lesions"])
            qc_rows.append(result["qc"])

    lesion_frame = pd.DataFrame.from_records(lesions)
    qc_frame = pd.DataFrame.from_records(qc_rows)
    if not lesion_frame.empty:
        lesion_frame = lesion_frame.sort_values(["case_id", "lesion_id"]).reset_index(drop=True)
        if lesion_frame["lesion_key"].duplicated().any():
            raise ValueError("Duplicate lesion_key values were generated")
    qc_frame = qc_frame.sort_values("case_id").reset_index(drop=True)
    exclusions = qc_frame.loc[qc_frame["error"].fillna("").ne("")].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(lesion_frame, lesion_manifest_path)
    atomic_csv(qc_frame, output_dir / "case_mask_qc.csv")
    atomic_csv(exclusions, output_dir / "mask_exclusions.csv")

    counts_by_variant = []
    if not lesion_frame.empty:
        counts_by_variant = json.loads(
            lesion_frame.groupby(["annotation_variant", "split_role"], dropna=False)
            .size()
            .reset_index(name="lesion_count")
            .to_json(orient="records")
        )
    primary_lesions = lesion_frame.loc[lesion_frame["protocol_role"].eq("primary")]
    external_lesions = lesion_frame.loc[
        lesion_frame["protocol_role"].eq("external_technical")
    ]
    summary = {
        "protocol_id": protocol_id,
        "protocol_version": config["protocol"]["version"],
        "case_manifest_sha256": sha256_file(case_manifest_path),
        "protocol_sha256": sha256_file(args.protocol),
        "data_root": str(args.data_root.resolve()),
        "selected_case_count": int(len(selected)),
        "mask_read_ok_count": int(qc_frame["mask_read_ok"].sum()),
        "nonempty_mask_count": int(qc_frame["mask_nonempty"].sum()),
        "case_exclusion_count": int(len(exclusions)),
        "lesion_count": int(len(lesion_frame)),
        "voxel_eligible_lesions": int(
            lesion_frame.get("primary_voxel_eligible_native_proxy", pd.Series(dtype=bool)).sum()
        ),
        "texture_eligible_lesions": int(
            lesion_frame.get("texture_eligible_native_proxy", pd.Series(dtype=bool)).sum()
        ),
        "primary_cohort": {
            "case_count": int(primary_lesions["case_id"].nunique()),
            "lesion_count": int(len(primary_lesions)),
            "voxel_eligible_lesions": int(
                primary_lesions["primary_voxel_eligible_native_proxy"].sum()
            ),
            "texture_eligible_lesions": int(
                primary_lesions["texture_eligible_native_proxy"].sum()
            ),
        },
        "external_technical_cohort": {
            "case_count": int(external_lesions["case_id"].nunique()),
            "lesion_count": int(len(external_lesions)),
            "voxel_eligible_lesions": int(
                external_lesions["primary_voxel_eligible_native_proxy"].sum()
            ),
            "texture_eligible_lesions": int(
                external_lesions["texture_eligible_native_proxy"].sum()
            ),
        },
        "lesion_counts_by_annotation_variant_and_split": counts_by_variant,
        "lesion_manifest_sha256": sha256_file(lesion_manifest_path),
        "connectivity": 26,
        "eligibility_note": (
            "Native-grid values are proxies; final inclusion is recomputed after registration "
            "on the 1x1x3 mm common grid."
        ),
    }
    atomic_json(summary, output_dir / "lesion_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
