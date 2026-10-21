#!/usr/bin/env python3
"""Export one compact phase 7 lesion map to NIfTI on demand."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk
import yaml

try:
    from .build_phase5_feature_panels import require, resolve_project_path
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase7_habitat_maps_v1.yaml"
)
DATASETS = {
    "raw": "raw_labels",
    "regularized": "regularized_labels",
    "uncertainty": "uncertainty",
    "distance": "minimum_centroid_distance",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--lesion-id", required=True)
    parser.add_argument("--panel", choices=("panel_a", "panel_b"), required=True)
    parser.add_argument("--map-kind", choices=tuple(DATASETS), default="raw")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    map_path = resolve_project_path(config["storage"]["output_directory"]) / config[
        "storage"
    ]["map_container"]
    require(map_path.is_file(), "Phase 7 map container is missing")
    output_path = args.output.resolve()
    require(
        args.overwrite or not output_path.exists(),
        f"Output exists; pass --overwrite: {output_path}",
    )
    with h5py.File(map_path, "r") as container:
        require(args.case_id in container["cases"], "Unknown case ID")
        case_group = container["cases"][args.case_id]
        require(
            args.lesion_id in case_group["lesions"], "Unknown lesion ID"
        )
        lesion_group = case_group["lesions"][args.lesion_id]
        require(
            args.panel in lesion_group["panels"],
            "Requested lesion is not eligible for this panel",
        )
        coordinates = np.asarray(lesion_group["index_zyx"], dtype=np.int32)
        values = np.asarray(
            lesion_group["panels"][args.panel][DATASETS[args.map_kind]]
        )
        shape = tuple(int(value) for value in case_group.attrs["shape_zyx"])
        if args.map_kind in ("raw", "regularized"):
            dense = np.zeros(shape, dtype=np.uint8)
            pixel_type = sitk.sitkUInt8
        else:
            dense = np.full(shape, np.nan, dtype=np.float32)
            pixel_type = sitk.sitkFloat32
        dense[
            coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
        ] = values
        image = sitk.GetImageFromArray(dense)
        image.SetSpacing(
            tuple(float(value) for value in case_group.attrs["spacing_xyz_mm"])
        )
        image.SetOrigin(
            tuple(float(value) for value in case_group.attrs["origin_xyz"])
        )
        image.SetDirection(
            tuple(
                float(value)
                for value in case_group.attrs["direction_row_major"]
            )
        )
        image = sitk.Cast(image, pixel_type)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        output_path.name.replace(".nii.gz", "") + ".tmp.nii.gz"
    )
    sitk.WriteImage(image, str(temporary), True)
    os.replace(temporary, output_path)
    print(output_path)


if __name__ == "__main__":
    main()
