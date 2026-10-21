#!/usr/bin/env python3
"""Fit development-only phase-3 QC thresholds and flag registration outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "habitats"
    / "prostate_mri_habitats_v1"
    / "phase3_registration"
)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "habitats" / "phase3_registration_v1_2.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--metrics", type=Path, default=PHASE3_DIR / "registration_metrics.csv")
    parser.add_argument("--output-dir", type=Path, default=PHASE3_DIR)
    parser.add_argument("--minimum-fit-cases", type=int, default=300)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.10g")
    os.replace(temporary, path)


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def robust_limits(values: pd.Series, robust_limit: float = 6.0) -> dict[str, float | int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    if numeric.empty:
        raise ValueError("Cannot fit a robust threshold without finite observations")
    median = float(np.median(numeric))
    mad = float(np.median(np.abs(numeric - median)))
    scale = float(1.4826 * mad)
    return {
        "median": median,
        "mad": mad,
        "robust_scale": scale,
        "lower": float(median - robust_limit * scale),
        "upper": float(median + robust_limit * scale),
        "fit_count": int(len(numeric)),
        "robust_limit": float(robust_limit),
    }


def append_reason(reasons: list[str], condition: bool, reason: str) -> None:
    if bool(condition):
        reasons.append(reason)


def vector_norm(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.sqrt(np.square(values).sum(axis=1)), index=frame.index)


def maximum_absolute(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.nanmax(np.abs(values), axis=1), index=frame.index)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    thresholds_path = args.output_dir / "phase3_qc_thresholds.json"
    flags_path = args.output_dir / "registration_qc_flags.csv"
    if (thresholds_path.exists() or flags_path.exists()) and not args.overwrite:
        raise FileExistsError("Refusing to replace phase-3 QC outputs; pass --overwrite")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metrics = pd.read_csv(args.metrics)
    if len(metrics) != 440 or metrics["case_id"].nunique() != 440:
        raise AssertionError("Phase-3 QC requires exactly 440 unique cases")
    if metrics["split_role"].eq("locked_test").any():
        raise AssertionError("Locked-test metrics detected in phase 3")
    forbidden = {"case_ISUP", "aggressive_csPCa", "high_grade_csPCa"}
    if forbidden & set(metrics.columns):
        raise AssertionError("Clinical outcome leaked into phase-3 metrics")

    metrics["success"] = as_bool(metrics["success"])
    metrics["exact_geometry_all_outputs"] = as_bool(metrics["exact_geometry_all_outputs"])
    for modality in ["t2w", "adc", "hbv"]:
        metrics[f"output_finite_{modality}"] = as_bool(metrics[f"output_finite_{modality}"])
    for modality in ["adc", "hbv"]:
        metrics[f"{modality}_parameters_finite"] = as_bool(
            metrics[f"{modality}_parameters_finite"]
        )
        metrics[f"{modality}_translation_norm_mm"] = vector_norm(
            metrics,
            [
                f"{modality}_translation_x_mm",
                f"{modality}_translation_y_mm",
                f"{modality}_translation_z_mm",
            ],
        )
        metrics[f"{modality}_maximum_absolute_rotation_deg"] = maximum_absolute(
            metrics,
            [
                f"{modality}_rotation_x_deg",
                f"{modality}_rotation_y_deg",
                f"{modality}_rotation_z_deg",
            ],
        )

    coverage_minimum = float(
        config["quality_control"]["lesion_common_fov_minimum_fraction"]
    )
    structural_pass = (
        metrics["success"]
        & metrics["exact_geometry_all_outputs"]
        & (pd.to_numeric(metrics["common_lesion_voxel_count"], errors="coerce") > 0)
        & (
            pd.to_numeric(
                metrics["lesion_inside_multimodal_fov_fraction"], errors="coerce"
            )
            >= coverage_minimum
        )
        & metrics[["output_finite_t2w", "output_finite_adc", "output_finite_hbv"]].all(axis=1)
    )
    development = metrics.loc[
        metrics["protocol_role"].eq("primary")
        & metrics["split_role"].eq("development")
        & structural_pass
    ].copy()
    if len(development) < int(args.minimum_fit_cases):
        raise AssertionError(
            f"Only {len(development)} structurally valid development cases; need {args.minimum_fit_cases}"
        )
    robust_limit = float(
        config["quality_control"]["quantitative_thresholds"]["robust_limit"]
    )
    fitted: dict[str, Any] = {}
    for modality in ["adc", "hbv"]:
        fitted[f"{modality}_metric_improvement"] = robust_limits(
            development[f"{modality}_metric_improvement"], robust_limit
        )
        fitted[f"{modality}_translation_norm_mm"] = robust_limits(
            development[f"{modality}_translation_norm_mm"], robust_limit
        )
        fitted[f"{modality}_maximum_absolute_rotation_deg"] = robust_limits(
            development[f"{modality}_maximum_absolute_rotation_deg"], robust_limit
        )

    rows: list[dict[str, Any]] = []
    for row in metrics.to_dict(orient="records"):
        hard: list[str] = []
        review: list[str] = []
        append_reason(hard, not bool(row["success"]), "registration_execution_failure")
        append_reason(
            hard,
            not bool(row["exact_geometry_all_outputs"]),
            "nonidentical_common_geometry",
        )
        append_reason(
            hard,
            int(row["common_lesion_voxel_count"]) <= 0,
            "empty_lesion_after_common_grid_resampling",
        )
        append_reason(
            hard,
            float(row["lesion_inside_multimodal_fov_fraction"]) < coverage_minimum,
            "lesion_outside_postregistration_multimodal_fov",
        )
        for modality in ["t2w", "adc", "hbv"]:
            append_reason(
                hard,
                not bool(row[f"output_finite_{modality}"]),
                f"nonfinite_{modality}_common_output",
            )
        if row["protocol_role"] == "primary":
            for modality in ["adc", "hbv"]:
                append_reason(
                    hard,
                    not bool(row[f"{modality}_parameters_finite"]),
                    f"nonfinite_{modality}_transform",
                )
                append_reason(
                    review,
                    float(row[f"{modality}_metric_improvement"])
                    < fitted[f"{modality}_metric_improvement"]["lower"],
                    f"low_{modality}_mutual_information_improvement",
                )
                append_reason(
                    review,
                    float(row[f"{modality}_translation_norm_mm"])
                    > fitted[f"{modality}_translation_norm_mm"]["upper"],
                    f"large_{modality}_translation",
                )
                append_reason(
                    review,
                    float(row[f"{modality}_maximum_absolute_rotation_deg"])
                    > fitted[f"{modality}_maximum_absolute_rotation_deg"]["upper"],
                    f"large_{modality}_rotation",
                )
        status = "hard_fail" if hard else "manual_review" if review else "pass_automated_qc"
        rows.append(
            {
                **row,
                "phase3_hard_fail": bool(hard),
                "phase3_review_required": bool(review),
                "phase3_hard_fail_reasons": ";".join(hard),
                "phase3_review_reasons": ";".join(review),
                "phase3_automated_status": status,
            }
        )
    flags = pd.DataFrame.from_records(rows)
    atomic_csv(flags, flags_path)
    thresholds = {
        "registration_protocol_id": config["registration_protocol"]["id"],
        "config_sha256": sha256_file(args.config),
        "registration_metrics_sha256": sha256_file(args.metrics),
        "fit_scope": "PI-CAI development only",
        "fit_case_count": int(len(development)),
        "outcomes_used": False,
        "lesion_common_fov_minimum_fraction": coverage_minimum,
        "fitted_thresholds": fitted,
    }
    atomic_json(thresholds, thresholds_path)
    summary = {
        "registration_protocol_id": config["registration_protocol"]["id"],
        "outcomes_used": False,
        "selected_cases": int(len(flags)),
        "hard_fail_cases": int(flags["phase3_hard_fail"].sum()),
        "review_required_cases": int(flags["phase3_review_required"].sum()),
        "status_counts": flags.groupby(
            ["protocol_role", "split_role", "phase3_automated_status"], dropna=False
        ).size().reset_index(name="case_count").to_dict(orient="records"),
        "visual_review_completion": "pending",
    }
    atomic_json(summary, args.output_dir / "phase3_qc_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
