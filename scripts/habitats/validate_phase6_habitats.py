#!/usr/bin/env python3
"""Validate phase 6 stability screening and habitat-discovery models."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

try:
    from .discover_phase6_habitats import (
        DEFAULT_CONFIG,
        FORBIDDEN_NAMES,
        require,
        resolve_project_path,
        sha256_file,
    )
except ImportError:
    from discover_phase6_habitats import (
        DEFAULT_CONFIG,
        FORBIDDEN_NAMES,
        require,
        resolve_project_path,
        sha256_file,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def assert_no_forbidden(names: list[str], context: str) -> None:
    lowered = {str(name).lower() for name in names}
    leaked = sorted(lowered & FORBIDDEN_NAMES)
    require(not leaked, f"{context}: forbidden clinical/outcome fields: {leaked}")


def validate_checksum(config_path: Path) -> str:
    observed = sha256_file(config_path)
    checksum_path = config_path.with_suffix(".sha256")
    require(checksum_path.is_file(), "Phase 6 checksum file is missing")
    fields = checksum_path.read_text(encoding="utf-8").strip().split()
    require(fields and fields[0] == observed, "Phase 6 config checksum mismatch")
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
            "model_container",
            "feature_selection",
            "k_selection_metrics",
            "summary",
            "qc_report",
        )
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    require(not missing, f"Missing phase 6 outputs: {missing}")
    require(paths["qc_report"].stat().st_size > 0, "Phase 6 QC PDF is empty")
    config_sha256 = validate_checksum(config_path)

    feature_selection = pd.read_csv(paths["feature_selection"])
    k_metrics = pd.read_csv(paths["k_selection_metrics"])
    assert_no_forbidden(feature_selection.columns.tolist(), "feature selection")
    assert_no_forbidden(k_metrics.columns.tolist(), "k selection")
    assert_no_forbidden(
        feature_selection["feature_name"].astype(str).tolist(),
        "feature names",
    )
    expected_k = set(int(value) for value in config["clustering"]["candidate_k"])
    require(
        set(k_metrics["panel"]) == {"panel_a", "panel_b"},
        "Unexpected panel set in k metrics",
    )
    for panel, group in k_metrics.groupby("panel"):
        require(set(group["k"].astype(int)) == expected_k, f"{panel}: missing k")
        require(group["k"].is_unique, f"{panel}: duplicate k row")
        require(group["selected"].astype(bool).sum() == 1, f"{panel}: selected k")
        require(
            np.isfinite(
                group[
                    [
                        "silhouette",
                        "calinski_harabasz",
                        "davies_bouldin",
                        "bootstrap_adjusted_rand_index_median",
                        "minimum_cluster_prevalence",
                        "minimum_lesion_presence_fraction",
                        "mean_rank",
                    ]
                ].to_numpy(dtype=float)
            ).all(),
            f"{panel}: non-finite k-selection metric",
        )

    phase5_metrics = pd.read_csv(
        resolve_project_path(config["inputs"]["phase5_metrics"])
    )
    development = phase5_metrics["split_role"].eq(
        config["inputs"]["fit_split_role"]
    )
    exclusion_csv = config["inputs"].get("fit_exclusion_csv")
    if exclusion_csv:
        excluded = set(
            pd.read_csv(resolve_project_path(exclusion_csv))["case_id"].astype(str)
        )
        development &= ~phase5_metrics["case_id"].astype(str).isin(excluded)
    external = phase5_metrics["split_role"].eq(
        config["inputs"]["transfer_split_role"]
    )
    expected_counts = {
        "panel_a": {
            "development": int(
                (development & phase5_metrics["panel_a_eligible"]).sum()
            ),
            "external": int(
                (external & phase5_metrics["panel_a_eligible"]).sum()
            ),
        },
        "panel_b": {
            "development": int(
                (development & phase5_metrics["panel_b_eligible"]).sum()
            ),
            "external": int(
                (external & phase5_metrics["panel_b_eligible"]).sum()
            ),
        },
    }
    phase5_path = resolve_project_path(config["inputs"]["phase5_container"])
    phase5_sha256 = sha256_file(phase5_path)

    selected_by_panel = {
        panel: group.loc[
            group["selected_for_clustering"].astype(bool)
        ].sort_values("selection_order")["feature_name"].astype(str).tolist()
        for panel, group in feature_selection.groupby("panel", sort=False)
    }
    minimum_icc = float(config["stability"]["minimum_icc"])
    selected_radiomics = feature_selection.loc[
        (feature_selection["panel"] == "panel_b")
        & feature_selection["feature_role"].eq("local_radiomics")
        & feature_selection["selected_for_clustering"].astype(bool)
    ]
    require(
        (
            selected_radiomics["icc_absolute_agreement"].astype(float)
            >= minimum_icc
        ).all(),
        "Panel B selected a radiomic feature below the ICC threshold",
    )

    with h5py.File(paths["model_container"], "r") as container:
        assert_no_forbidden(list(container.attrs.keys()), "HDF5 root attrs")
        require(bool(container.attrs["complete"]), "HDF5 completion marker false")
        require(container.attrs["run_scope"] == "full", "HDF5 is not full")
        require(
            container.attrs["protocol_id"] == config["protocol"]["id"],
            "HDF5 protocol mismatch",
        )
        require(
            container.attrs["config_sha256"] == config_sha256,
            "HDF5 config checksum mismatch",
        )
        require(
            container.attrs["phase5_container_sha256"] == phase5_sha256,
            "HDF5 phase 5 checksum mismatch",
        )
        require(not bool(container.attrs["outcomes_used"]), "Outcomes flag true")
        require(
            not bool(container.attrs["clinical_variables_used"]),
            "Clinical variables flag true",
        )
        require(
            container.attrs["fit_scope"] == config["inputs"]["fit_split_role"],
            "Fit scope is not development",
        )
        require(
            container.attrs["transfer_scope"]
            == config["inputs"]["transfer_split_role"],
            "Transfer scope mismatch",
        )

        stability = container["stability"]
        stability_names = [
            value.decode() if isinstance(value, bytes) else str(value)
            for value in stability["feature_names"][:]
        ]
        lesion_keys = stability["lesion_keys"][:]
        values = stability["perturbed_lesion_medians"]
        icc = np.asarray(stability["icc_absolute_agreement"], dtype=float)
        require(len(stability_names) == 24, "Unexpected radiomics feature count")
        require(
            values.shape == (len(lesion_keys), 3, len(stability_names)),
            "Unexpected stability tensor shape",
        )
        require(
            len(lesion_keys) == expected_counts["panel_b"]["development"],
            "Stability did not cover every development Panel B lesion",
        )
        require(np.isfinite(icc).all(), "A phase 6 ICC is non-finite")

        for panel in ("panel_a", "panel_b"):
            group = container["panels"][panel]
            assert_no_forbidden(list(group.attrs.keys()), f"{panel} attrs")
            names = [
                value.decode() if isinstance(value, bytes) else str(value)
                for value in group["selected_feature_names"][:]
            ]
            assert_no_forbidden(names, f"{panel} selected names")
            require(names == selected_by_panel[panel], f"{panel}: feature mismatch")
            require(
                int(group.attrs["development_lesion_count"])
                == expected_counts[panel]["development"],
                f"{panel}: development lesion count mismatch",
            )
            require(
                int(group.attrs["external_lesion_count"])
                == expected_counts[panel]["external"],
                f"{panel}: external lesion count mismatch",
            )
            require(
                group.attrs["fit_split_role"]
                == config["inputs"]["fit_split_role"],
                f"{panel}: fit split mismatch",
            )
            require(not bool(group.attrs["external_refit"]), f"{panel}: external refit")
            selected_k = int(group.attrs["selected_k"])
            transformed = np.asarray(group["centroids_transformed"])
            original = np.asarray(group["centroids_original_features"])
            require(
                transformed.shape[0] == selected_k,
                f"{panel}: transformed centroid count mismatch",
            )
            require(
                original.shape == (selected_k, len(names)),
                f"{panel}: original centroid shape mismatch",
            )
            require(
                np.isfinite(transformed).all() and np.isfinite(original).all(),
                f"{panel}: non-finite centroid",
            )
            for prevalence_name in (
                "development_cluster_prevalence",
                "external_cluster_prevalence",
            ):
                prevalence = np.asarray(group[prevalence_name], dtype=float)
                require(
                    len(prevalence) == selected_k
                    and np.isfinite(prevalence).all()
                    and np.isclose(prevalence.sum(), 1.0),
                    f"{panel}: invalid {prevalence_name}",
                )
            if panel == "panel_a":
                require("pca" not in group, "Panel A unexpectedly uses PCA")
            else:
                require("pca" in group, "Panel B PCA is missing")
                pca = group["pca"]
                require(
                    int(pca["components"].shape[0])
                    <= int(
                        config["feature_preprocessing"]["panel_b"][
                            "maximum_components"
                        ]
                    ),
                    "Panel B exceeds PCA component limit",
                )
                require(
                    float(pca.attrs["retained_variance"])
                    >= float(
                        config["feature_preprocessing"]["panel_b"][
                            "variance_retained"
                        ]
                    ),
                    "Panel B PCA retained insufficient variance",
                )

    previous = json.loads(paths["summary"].read_text(encoding="utf-8"))
    require(previous["run_scope"] == "full", "Summary is not a full run")
    final_status = (
        "PASS"
        if bool(previous["panel_a_all_gates_passed"])
        and bool(previous["panel_b_all_gates_passed"])
        else "QC_GATE_NOT_MET"
    )
    summary = {
        **previous,
        "status": final_status,
        "authoritative_validation": True,
        "outcome_fields_absent_from_outputs": True,
        "development_only_fit_verified": True,
        "external_transform_without_refit_verified": True,
        "stability_tensor_shape_verified": True,
        "canonical_model_shapes_verified": True,
        "filesystem_output_count": 5,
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
