#!/usr/bin/env python3
"""Validate phase 7 compact habitat maps and spatial descriptors."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.special import xlogy

try:
    from .build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from .reconstruct_phase7_habitat_maps import DEFAULT_CONFIG
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from reconstruct_phase7_habitat_maps import DEFAULT_CONFIG


FORBIDDEN_NAMES = {
    "case_cspca",
    "case_isup",
    "lesion_isup",
    "aggressive_cspca",
    "high_grade_cspca",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def assert_no_forbidden(names: list[str], context: str) -> None:
    lowered = {str(name).lower() for name in names}
    leaked = sorted(lowered & FORBIDDEN_NAMES)
    require(not leaked, f"{context}: forbidden outcome fields: {leaked}")


def validate_checksum(config_path: Path) -> str:
    checksum_path = config_path.with_suffix(".sha256")
    observed = sha256_file(config_path)
    require(checksum_path.is_file(), "Phase 7 checksum file is missing")
    fields = checksum_path.read_text(encoding="utf-8").strip().split()
    require(fields and fields[0] == observed, "Phase 7 config checksum mismatch")
    return observed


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
        for name in (
            "map_container",
            "lesion_descriptors",
            "summary",
            "qc_report",
        )
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    require(not missing, f"Missing phase 7 outputs: {missing}")
    require(paths["qc_report"].stat().st_size > 0, "Phase 7 QC PDF is empty")
    config_sha256 = validate_checksum(config_path)
    descriptors = pd.read_csv(paths["lesion_descriptors"])
    assert_no_forbidden(descriptors.columns.tolist(), "Descriptor columns")
    require(
        not descriptors.duplicated(["lesion_key", "panel"]).any(),
        "Duplicate lesion-panel descriptor rows",
    )
    expected_panel_counts = {
        str(key): int(value)
        for key, value in config["inputs"]["required_panel_map_counts"].items()
    }
    require(
        descriptors.groupby("panel").size().to_dict() == expected_panel_counts,
        "Unexpected descriptor panel counts",
    )

    phase5_path = resolve_project_path(config["inputs"]["phase5_container"])
    phase6_path = resolve_project_path(config["inputs"]["phase6_models"])
    phase5_sha256 = sha256_file(phase5_path)
    phase6_sha256 = sha256_file(phase6_path)
    fraction_tolerance = float(
        config["quality_control"]["fraction_tolerance"]
    )
    checked_voxels = 0
    checked_maps = 0
    with (
        h5py.File(paths["map_container"], "r") as maps,
        h5py.File(phase5_path, "r") as phase5,
    ):
        assert_no_forbidden(list(maps.attrs.keys()), "HDF5 root attrs")
        require(bool(maps.attrs["complete"]), "HDF5 completion marker false")
        require(maps.attrs["run_scope"] == "full", "HDF5 is not full")
        require(
            maps.attrs["protocol_id"] == config["protocol"]["id"],
            "HDF5 protocol mismatch",
        )
        require(
            maps.attrs["config_sha256"] == config_sha256,
            "HDF5 config checksum mismatch",
        )
        require(
            maps.attrs["phase5_container_sha256"] == phase5_sha256,
            "HDF5 phase 5 checksum mismatch",
        )
        require(
            maps.attrs["phase6_model_sha256"] == phase6_sha256,
            "HDF5 phase 6 checksum mismatch",
        )
        require(not bool(maps.attrs["outcomes_used"]), "Outcomes flag is true")
        require(
            not bool(maps.attrs["clinical_variables_used"]),
            "Clinical variable flag is true",
        )
        require(not bool(maps.attrs["external_refit"]), "External model was refit")
        require(
            set(maps["cases"].keys()) == set(phase5["cases"].keys()),
            "Map case set mismatch",
        )
        require(
            len(maps["cases"]) == int(config["inputs"]["required_case_count"]),
            "Unexpected map case count",
        )
        observed_lesions = 0
        observed_panels = {"panel_a": 0, "panel_b": 0}
        for case_id in maps["cases"]:
            map_case = maps["cases"][case_id]
            phase5_case = phase5["cases"][case_id]
            require(
                set(map_case["lesions"].keys())
                == set(phase5_case["lesions"].keys()),
                f"{case_id}: lesion set mismatch",
            )
            for lesion_id in map_case["lesions"]:
                observed_lesions += 1
                map_lesion = map_case["lesions"][lesion_id]
                phase5_lesion = phase5_case["lesions"][lesion_id]
                coordinates = np.asarray(map_lesion["index_zyx"])
                require(
                    np.array_equal(
                        coordinates,
                        np.asarray(phase5_lesion["index_zyx"]),
                    ),
                    f"{case_id}/{lesion_id}: coordinate roundtrip failed",
                )
                expected_panels = {
                    panel
                    for panel, dataset in {
                        "panel_a": "panel_a_features",
                        "panel_b": "panel_b_features",
                    }.items()
                    if dataset in phase5_lesion
                }
                require(
                    set(map_lesion["panels"].keys()) == expected_panels,
                    f"{case_id}/{lesion_id}: panel presence mismatch",
                )
                for panel in expected_panels:
                    observed_panels[panel] += 1
                    checked_maps += 1
                    panel_group = map_lesion["panels"][panel]
                    k = int(maps.attrs[f"{panel}_selected_k"])
                    raw = np.asarray(panel_group["raw_labels"])
                    regularized = np.asarray(
                        panel_group["regularized_labels"]
                    )
                    uncertainty = np.asarray(panel_group["uncertainty"])
                    distance = np.asarray(
                        panel_group["minimum_centroid_distance"]
                    )
                    require(
                        len(raw)
                        == len(regularized)
                        == len(uncertainty)
                        == len(distance)
                        == len(coordinates),
                        f"{case_id}/{lesion_id}/{panel}: row mismatch",
                    )
                    require(
                        set(np.unique(raw)).issubset(set(range(1, k + 1))),
                        f"{case_id}/{lesion_id}/{panel}: bad primary labels",
                    )
                    require(
                        set(np.unique(regularized)).issubset(
                            set(range(0, k + 1))
                        ),
                        f"{case_id}/{lesion_id}/{panel}: bad secondary labels",
                    )
                    require(
                        np.isfinite(uncertainty).all()
                        and np.all((uncertainty >= 0) & (uncertainty <= 1)),
                        f"{case_id}/{lesion_id}/{panel}: bad uncertainty",
                    )
                    require(
                        np.isfinite(distance).all() and np.all(distance >= 0),
                        f"{case_id}/{lesion_id}/{panel}: bad distance",
                    )
                    checked_voxels += len(raw)
        require(
            observed_lesions == int(config["inputs"]["required_lesion_count"]),
            "Unexpected lesion count",
        )
        require(observed_panels == expected_panel_counts, "HDF5 panel count mismatch")

    for panel, group in descriptors.groupby("panel"):
        k = int(group["habitat_count"].iloc[0])
        fraction_columns = [f"h{habitat}_fraction" for habitat in range(1, k + 1)]
        volume_columns = [f"h{habitat}_volume_ml" for habitat in range(1, k + 1)]
        require(
            np.allclose(
                group[fraction_columns].sum(axis=1),
                1.0,
                atol=fraction_tolerance,
                rtol=0,
            ),
            f"{panel}: habitat fractions do not sum to one",
        )
        require(
            np.allclose(
                group[volume_columns].sum(axis=1),
                group["lesion_volume_ml"],
                atol=1e-6,
                rtol=0,
            ),
            f"{panel}: habitat volumes are not conserved",
        )
        fractions = group[fraction_columns].to_numpy(dtype=float)
        entropy = -np.sum(xlogy(fractions, fractions), axis=1)
        require(
            np.allclose(entropy, group["shannon_entropy"], atol=1e-8, rtol=0),
            f"{panel}: Shannon entropy mismatch",
        )

    previous = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary = {
        **previous,
        "status": "PASS",
        "authoritative_validation": True,
        "coordinate_roundtrip_verified": True,
        "primary_labels_complete": True,
        "habitat_fraction_conservation_verified": True,
        "habitat_volume_conservation_verified": True,
        "outcome_fields_absent_from_outputs": True,
        "checked_map_count": checked_maps,
        "checked_voxel_count": checked_voxels,
        "filesystem_output_count": 4,
    }
    temporary = paths["summary"].with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, paths["summary"])
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
