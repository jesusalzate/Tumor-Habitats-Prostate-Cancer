#!/usr/bin/env python3
"""Validate phase 4 HDF5 contents and write the authoritative summary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import yaml

from preprocess_phase4_modalities import (
    DEFAULT_CONFIG,
    MODALITIES,
    PROJECT_ROOT,
    REQUIRED_DATASETS,
    require,
    resolve_project_path,
    robust_location_scale,
    sha256_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def validate_checksum_file(config_path: Path) -> str:
    checksum_path = config_path.with_suffix(".sha256")
    observed = sha256_file(config_path)
    if checksum_path.is_file():
        fields = checksum_path.read_text(encoding="utf-8").strip().split()
        require(len(fields) >= 1, "Phase 4 checksum file is empty")
        require(fields[0] == observed, "Phase 4 configuration checksum mismatch")
    return observed


def validate_metrics(
    metrics: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    expected_count = int(config["inputs"]["required_case_count"])
    expected_splits = {
        str(key): int(value)
        for key, value in config["inputs"]["required_split_counts"].items()
    }
    require(len(metrics) == expected_count, "Unexpected phase 4 metrics row count")
    require(metrics["case_id"].is_unique, "Duplicate phase 4 case IDs")
    require(
        metrics.groupby("split_role").size().to_dict() == expected_splits,
        "Unexpected phase 4 split counts",
    )
    require(
        "locked_test" not in set(metrics["split_role"]),
        "Locked test cases leaked into phase 4",
    )
    require(
        set(metrics["phase3_registration_strategy"])
        == {config["protocol"]["required_phase3_strategy"]},
        "Phase 4 did not consume the frozen identity resample-to-match outputs",
    )
    require(
        metrics["exact_geometry_preserved"].astype(bool).all(),
        "Geometry preservation flag failed",
    )
    require(
        np.allclose(metrics["lesion_valid_fraction"].astype(float), 1.0),
        "A lesion is not fully covered by the multimodal valid mask",
    )
    require(
        metrics["t2w_n4_applied"].astype(bool).all(),
        "N4 was not applied to every production T2W",
    )

    median_tolerance = float(
        config["quality_control"][
            "require_normalized_roi_median_absolute_maximum"
        ]
    )
    scale_tolerance = float(
        config["quality_control"][
            "require_normalized_roi_robust_scale_tolerance"
        ]
    )
    for modality in MODALITIES:
        require(
            metrics[f"{modality}_normalized_application_finite"].astype(bool).all(),
            f"{modality}: non-finite normalized output",
        )
        require(
            (
                metrics[f"{modality}_normalized_roi_median"]
                .astype(float)
                .abs()
                <= median_tolerance
            ).all(),
            f"{modality}: normalized median tolerance failed",
        )
        require(
            np.allclose(
                metrics[f"{modality}_normalized_roi_robust_scale"].astype(float),
                1.0,
                atol=scale_tolerance,
                rtol=0,
            ),
            f"{modality}: normalized robust scale tolerance failed",
        )

    return {
        "adc_numerical_plausibility_warning_count": int(
            metrics["adc_unit_status"].eq("warning").sum()
        ),
        "adc_numerical_plausibility_warning_case_ids": metrics.loc[
            metrics["adc_unit_status"].eq("warning"), "case_id"
        ].tolist(),
        "hbv_missing_b_value_count": int(
            (~metrics["hbv_b_value_status"].eq("available")).sum()
        ),
        "hbv_available_b_value_count": int(
            metrics["hbv_b_value_status"].eq("available").sum()
        ),
    }


def validate_container(
    container_path: Path,
    metrics: pd.DataFrame,
    config: dict[str, Any],
    config_sha256: str,
) -> dict[str, Any]:
    expected_case_ids = set(metrics["case_id"])
    median_tolerance = float(
        config["quality_control"][
            "require_normalized_roi_median_absolute_maximum"
        ]
    )
    scale_tolerance = float(
        config["quality_control"][
            "require_normalized_roi_robust_scale_tolerance"
        ]
    )
    checked_voxels = 0
    with h5py.File(container_path, "r") as container:
        require(bool(container.attrs["complete"]), "HDF5 completion marker is false")
        require(container.attrs["run_scope"] == "full", "HDF5 is not a full run")
        require(
            not bool(container.attrs["n4_skipped_diagnostic"]),
            "Production HDF5 skipped N4",
        )
        require(
            container.attrs["protocol_id"] == config["protocol"]["id"],
            "HDF5 protocol ID mismatch",
        )
        require(
            container.attrs["config_sha256"] == config_sha256,
            "HDF5 configuration checksum mismatch",
        )
        require(
            container.attrs["phase3_registration_strategy"]
            == config["protocol"]["required_phase3_strategy"],
            "HDF5 phase 3 strategy mismatch",
        )
        cases = container["cases"]
        require(set(cases.keys()) == expected_case_ids, "HDF5 case set mismatch")

        for case_id in sorted(cases.keys()):
            group = cases[case_id]
            require(
                set(group.keys()) == set(REQUIRED_DATASETS),
                f"{case_id}: unexpected HDF5 dataset set",
            )
            shapes = {
                tuple(group[dataset].shape) for dataset in REQUIRED_DATASETS
            }
            require(len(shapes) == 1, f"{case_id}: HDF5 shape mismatch")

            lesion = np.asarray(group["lesion_mask"], dtype=np.uint8)
            gland = np.asarray(group["whole_gland_mask"], dtype=np.uint8)
            valid = np.asarray(group["multimodal_valid_mask"], dtype=np.uint8)
            require(set(np.unique(lesion)).issubset({0, 1}), f"{case_id}: bad lesion")
            require(set(np.unique(gland)).issubset({0, 1}), f"{case_id}: bad gland")
            require(set(np.unique(valid)).issubset({0, 1}), f"{case_id}: bad validity")
            lesion_bool = lesion.astype(bool)
            gland_bool = gland.astype(bool)
            valid_bool = valid.astype(bool)
            require(lesion_bool.any(), f"{case_id}: empty lesion")
            require(gland_bool.any(), f"{case_id}: empty gland")
            require(valid_bool[lesion_bool].all(), f"{case_id}: invalid lesion voxel")
            normalization_roi = gland_bool & valid_bool
            require(normalization_roi.any(), f"{case_id}: empty normalization ROI")

            for modality in MODALITIES:
                array = np.asarray(group[modality], dtype=np.float32)
                require(
                    np.isfinite(array).all(),
                    f"{case_id}/{modality}: non-finite HDF5 value",
                )
                require(
                    np.count_nonzero(array[~valid_bool]) == 0,
                    f"{case_id}/{modality}: nonzero value outside validity mask",
                )
                center, scale, _ = robust_location_scale(
                    array[normalization_roi]
                )
                require(
                    abs(center) <= median_tolerance,
                    f"{case_id}/{modality}: HDF5 ROI median is not zero",
                )
                require(
                    np.isclose(scale, 1.0, atol=scale_tolerance, rtol=0),
                    f"{case_id}/{modality}: HDF5 ROI robust scale is not one",
                )
                checked_voxels += int(array.size)

    return {
        "hdf5_case_count": len(expected_case_ids),
        "hdf5_dataset_count": len(expected_case_ids) * len(REQUIRED_DATASETS),
        "normalized_voxels_checked": checked_voxels,
        "hdf5_complete": True,
        "hdf5_run_scope": "full",
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_directory = (
        args.output_dir.resolve()
        if args.output_dir
        else resolve_project_path(config["storage"]["output_directory"])
    )
    paths = {
        name: output_directory / config["storage"][name]
        for name in ("container", "metrics", "summary", "qc_report")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    require(not missing, f"Missing phase 4 outputs: {missing}")

    config_sha256 = validate_checksum_file(config_path)
    metrics = pd.read_csv(paths["metrics"])
    metric_summary = validate_metrics(metrics, config)
    container_summary = validate_container(
        paths["container"], metrics, config, config_sha256
    )

    previous_summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary = {
        **previous_summary,
        **metric_summary,
        **container_summary,
        "status": "PASS",
        "authoritative_validation": True,
        "protocol_id": config["protocol"]["id"],
        "config_sha256": config_sha256,
        "case_count": int(len(metrics)),
        "development_case_count": int(
            metrics["split_role"].eq("development").sum()
        ),
        "external_technical_case_count": int(
            metrics["split_role"].eq("external_technical").sum()
        ),
        "all_geometry_preserved": True,
        "all_lesions_fully_valid": True,
        "all_normalized_arrays_finite": True,
        "all_values_outside_validity_mask_zero": True,
        "all_normalized_roi_medians_zero": True,
        "all_normalized_roi_robust_scales_one": True,
        "primary_registration": "physical_identity_resample_to_match",
        "locked_test_processed": False,
        "filesystem_output_count": 4,
        "metadata_limitations": [
            (
                "HBV b-value is absent from the current case manifest; missing values "
                "were recorded and were not inferred."
            )
        ],
    }
    temporary_summary = paths["summary"].with_suffix(".json.tmp")
    temporary_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_summary, paths["summary"])
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
