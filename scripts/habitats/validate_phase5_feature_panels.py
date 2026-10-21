#!/usr/bin/env python3
"""Validate the authoritative phase 5 feature-panel outputs."""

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

from build_phase5_feature_panels import (
    DEFAULT_CONFIG,
    MODALITIES,
    radiomics_feature_names,
    require,
    resolve_project_path,
    sha256_file,
)


FORBIDDEN_NAMES = {
    "case_cspca",
    "case_isup",
    "lesion_isup",
    "aggressive_cspca",
    "high_grade_cspca",
    "original_mask_label",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def validate_checksum(config_path: Path) -> str:
    observed = sha256_file(config_path)
    checksum_path = config_path.with_suffix(".sha256")
    require(checksum_path.is_file(), "Phase 5 checksum file is missing")
    fields = checksum_path.read_text(encoding="utf-8").strip().split()
    require(fields and fields[0] == observed, "Phase 5 configuration checksum mismatch")
    return observed


def expected_feature_names(config: dict[str, Any]) -> tuple[list[str], list[str]]:
    panel_a = list(config["panels"]["panel_a"]["feature_names"])
    radiomics = [
        f"{modality}_{feature}"
        for modality in MODALITIES
        for feature in radiomics_feature_names(config["panels"]["panel_b"])
    ]
    return panel_a, panel_a + radiomics


def assert_no_forbidden_names(names: list[str], context: str) -> None:
    lowered = {str(name).lower() for name in names}
    leaked = sorted(lowered & FORBIDDEN_NAMES)
    require(not leaked, f"{context}: forbidden outcome-like fields found: {leaked}")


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
        for name in ("container", "lesion_metrics", "summary", "qc_report")
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    require(not missing, f"Missing phase 5 outputs: {missing}")
    config_sha256 = validate_checksum(config_path)

    metrics = pd.read_csv(paths["lesion_metrics"])
    assert_no_forbidden_names(metrics.columns.tolist(), "metrics")
    require(metrics["lesion_key"].is_unique, "Duplicate lesion keys in metrics")
    require(
        "locked_test" not in set(metrics["split_role"]),
        "Locked test leaked into phase 5",
    )

    lesion_manifest = pd.read_csv(
        resolve_project_path(config["inputs"]["lesion_manifest"])
    )
    phase4_path = resolve_project_path(config["inputs"]["phase4_container"])
    with h5py.File(phase4_path, "r") as phase4:
        expected_cases = set(str(case_id) for case_id in phase4["cases"].keys())
    require(
        len(expected_cases) == int(config["inputs"]["required_case_count"]),
        "Unexpected expected phase 5 case count",
    )
    expected_lesions = set(
        lesion_manifest.loc[
            lesion_manifest["case_id"].astype(str).isin(expected_cases), "lesion_key"
        ].astype(str)
    )
    require(set(metrics["case_id"].astype(str)) == expected_cases, "Metrics case set mismatch")
    require(
        set(metrics["lesion_key"].astype(str)) == expected_lesions,
        "Metrics lesion set mismatch",
    )
    expected_splits = {
        str(key): int(value)
        for key, value in config["inputs"]["required_split_counts"].items()
    }
    observed_splits = (
        metrics[["case_id", "split_role"]]
        .drop_duplicates()
        .groupby("split_role")
        .size()
        .to_dict()
    )
    require(observed_splits == expected_splits, "Unexpected phase 5 split counts")

    panel_a_names, panel_b_names = expected_feature_names(config)
    panel_a_minimum = int(
        config["eligibility"]["panel_a"]["minimum_common_grid_voxels"]
    )
    panel_b_minimum = int(
        config["eligibility"]["panel_b"]["minimum_common_grid_voxels"]
    )
    interior_minimum = int(
        config["eligibility"]["panel_b"][
            "minimum_interior_voxels_with_full_kernel"
        ]
    )
    finite_minimum = float(
        config["quality_control"][
            "require_panel_b_radiomics_finite_fraction_minimum"
        ]
    )
    checked_rows = 0
    with h5py.File(paths["container"], "r") as container:
        assert_no_forbidden_names(list(container.attrs.keys()), "HDF5 root attrs")
        require(bool(container.attrs["complete"]), "HDF5 completion marker is false")
        require(container.attrs["run_scope"] == "full", "HDF5 is not a full run")
        require(
            container.attrs["protocol_id"] == config["protocol"]["id"],
            "HDF5 protocol mismatch",
        )
        require(
            container.attrs["config_sha256"] == config_sha256,
            "HDF5 config checksum mismatch",
        )
        require(not bool(container.attrs["outcomes_used"]), "Outcomes-used flag is true")
        require(
            not bool(container.attrs["clinical_variables_used"]),
            "Clinical-variables-used flag is true",
        )
        require(
            json.loads(container.attrs["panel_a_feature_names_json"]) == panel_a_names,
            "Panel A feature order mismatch",
        )
        require(
            json.loads(container.attrs["panel_b_feature_names_json"]) == panel_b_names,
            "Panel B feature order mismatch",
        )
        cases = container["cases"]
        require(set(cases.keys()) == expected_cases, "HDF5 case set mismatch")

        observed_lesions: set[str] = set()
        for case_id in sorted(cases.keys()):
            case_group = cases[case_id]
            assert_no_forbidden_names(
                list(case_group.attrs.keys()), f"{case_id} attrs"
            )
            for lesion_id, lesion_group in case_group["lesions"].items():
                assert_no_forbidden_names(
                    list(lesion_group.attrs.keys()),
                    f"{case_id}/{lesion_id} attrs",
                )
                assert_no_forbidden_names(
                    list(lesion_group.keys()), f"{case_id}/{lesion_id} datasets"
                )
                lesion_key = str(lesion_group.attrs["lesion_key"])
                observed_lesions.add(lesion_key)
                coordinates = np.asarray(lesion_group["index_zyx"])
                physical = np.asarray(lesion_group["physical_xyz_mm"])
                require(
                    coordinates.ndim == 2 and coordinates.shape[1] == 3,
                    f"{lesion_key}: invalid index shape",
                )
                require(
                    physical.shape == coordinates.shape,
                    f"{lesion_key}: physical coordinate shape mismatch",
                )
                require(np.isfinite(physical).all(), f"{lesion_key}: non-finite coordinates")
                voxel_count = int(lesion_group.attrs["common_voxel_count"])
                interior_count = int(
                    lesion_group.attrs["interior_voxel_count_kernel5x5"]
                )
                require(len(coordinates) == voxel_count, f"{lesion_key}: row mismatch")
                a_eligible = voxel_count >= panel_a_minimum
                b_eligible = (
                    voxel_count >= panel_b_minimum
                    and interior_count >= interior_minimum
                )
                require(
                    bool(lesion_group.attrs["panel_a_eligible"]) == a_eligible,
                    f"{lesion_key}: Panel A eligibility mismatch",
                )
                require(
                    bool(lesion_group.attrs["panel_b_eligible"]) == b_eligible,
                    f"{lesion_key}: Panel B eligibility mismatch",
                )
                require(
                    ("panel_a_features" in lesion_group) == a_eligible,
                    f"{lesion_key}: Panel A dataset presence mismatch",
                )
                require(
                    ("panel_b_features" in lesion_group) == b_eligible,
                    f"{lesion_key}: Panel B dataset presence mismatch",
                )
                if a_eligible:
                    panel_a = np.asarray(lesion_group["panel_a_features"])
                    require(
                        panel_a.shape == (voxel_count, len(panel_a_names)),
                        f"{lesion_key}: Panel A shape mismatch",
                    )
                    require(np.isfinite(panel_a).all(), f"{lesion_key}: bad Panel A values")
                if b_eligible:
                    panel_b = np.asarray(lesion_group["panel_b_features"])
                    require(
                        panel_b.shape == (voxel_count, len(panel_b_names)),
                        f"{lesion_key}: Panel B shape mismatch",
                    )
                    require(
                        np.array_equal(panel_b[:, : len(panel_a_names)], panel_a),
                        f"{lesion_key}: Panel B does not preserve Panel A",
                    )
                    finite_fraction = float(
                        np.isfinite(panel_b[:, len(panel_a_names) :]).mean()
                    )
                    require(
                        finite_fraction >= finite_minimum,
                        f"{lesion_key}: excessive non-finite radiomics",
                    )
                    checked_rows += voxel_count
        require(observed_lesions == expected_lesions, "HDF5 lesion set mismatch")

    previous_summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary = {
        **previous_summary,
        "status": "PASS",
        "authoritative_validation": True,
        "case_count": len(expected_cases),
        "lesion_count": len(expected_lesions),
        "panel_a_feature_count": len(panel_a_names),
        "panel_b_feature_count": len(panel_b_names),
        "panel_b_radiomics_feature_count": len(panel_b_names) - len(panel_a_names),
        "panel_b_rows_independently_checked": checked_rows,
        "outcome_fields_absent_from_outputs": True,
        "locked_test_processed": False,
        "filesystem_output_count": 4,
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
