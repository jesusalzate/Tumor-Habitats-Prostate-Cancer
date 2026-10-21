#!/usr/bin/env python3
"""Fit development-only QC fences and apply frozen rules without outcomes."""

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
DEFAULT_PHASE1_DIR = (
    PROJECT_ROOT / "artifacts" / "habitats" / "prostate_mri_habitats_v1"
)
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "habitats" / "phase2_qc_v1_1.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--metrics-dir", type=Path, default=DEFAULT_PHASE1_DIR / "phase2_qc")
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


def robust_log_fence(values: pd.Series, robust_z_limit: float = 6.0) -> dict[str, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    numeric = numeric.loc[numeric >= 0]
    if numeric.empty:
        raise ValueError("Cannot fit a robust fence without nonnegative finite values")
    transformed = np.log1p(numeric.to_numpy())
    median = float(np.median(transformed))
    mad = float(np.median(np.abs(transformed - median)))
    robust_scale = 1.4826 * mad
    if robust_scale == 0:
        lower = upper = float(np.expm1(median))
    else:
        lower = float(max(0.0, np.expm1(median - robust_z_limit * robust_scale)))
        upper = float(np.expm1(median + robust_z_limit * robust_scale))
    return {
        "lower": lower,
        "upper": upper,
        "log1p_median": median,
        "log1p_mad": mad,
        "robust_z_limit": float(robust_z_limit),
        "fit_count": int(len(numeric)),
    }


def append_reason(reasons: list[str], condition: bool, reason: str) -> None:
    if bool(condition):
        reasons.append(reason)


def containment_requires_review(value: float, geometry: dict[str, Any]) -> bool:
    action = geometry.get("lesion_inside_gland_with_tolerance_action", "manual_review")
    if action == "informational_only":
        return False
    if action == "manual_review":
        threshold = geometry["lesion_inside_gland_with_tolerance_review_minimum_fraction"]
        return float(value) < float(threshold)
    raise ValueError(f"Unsupported lesion-gland containment action: {action}")


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    case_path = args.metrics_dir / "case_qc_metrics.csv"
    image_path = args.metrics_dir / "image_qc_metrics.csv"
    thresholds_path = args.metrics_dir / "phase2_qc_thresholds.json"
    case_flags_path = args.metrics_dir / "case_qc_flags.csv"
    image_flags_path = args.metrics_dir / "image_qc_flags.csv"
    protected = [thresholds_path, case_flags_path, image_flags_path]
    if any(path.exists() for path in protected) and not args.overwrite:
        raise FileExistsError("Refusing to replace frozen phase-2 QC outputs; pass --overwrite")

    cases = pd.read_csv(case_path)
    images = pd.read_csv(image_path)
    forbidden = {"case_ISUP", "aggressive_csPCa", "high_grade_csPCa"}
    present_forbidden = sorted(forbidden & (set(cases.columns) | set(images.columns)))
    if present_forbidden:
        raise ValueError(f"Outcome columns are forbidden in QC fitting: {present_forbidden}")

    development = images.loc[
        images["protocol_role"].eq("primary") & images["split_role"].eq("development")
    ].copy()
    if development["case_id"].nunique() != 340:
        raise ValueError("QC fence fitting requires exactly 340 development patients")
    outlier_config = config["development_intensity_outliers"]
    fitted_fences: dict[str, dict[str, dict[str, float]]] = {}
    for modality in ["t2w", "adc", "hbv"]:
        fitted_fences[modality] = {}
        modality_rows = development.loc[development["modality"].eq(modality)]
        for metric in outlier_config["metrics"]:
            fitted_fences[modality][metric] = robust_log_fence(
                modality_rows[metric],
                robust_z_limit=float(outlier_config["robust_z_limit"]),
            )

    geometry = config["geometry"]
    integrity = config["intensity_integrity"]
    allowed_orientations = set(geometry["allowed_orientation_codes"])
    image_flag_rows: list[dict[str, Any]] = []
    for row in images.itertuples(index=False):
        hard: list[str] = []
        review: list[str] = []
        append_reason(
            hard,
            float(row.finite_fraction) < float(integrity["finite_fraction_required"]),
            "nonfinite_image_voxels",
        )
        append_reason(
            hard,
            float(row.roi_finite_fraction) < float(integrity["roi_finite_fraction_required"]),
            "nonfinite_roi_voxels",
        )
        append_reason(
            hard,
            int(row.roi_voxel_count) < int(integrity["roi_voxel_count_minimum"]),
            "empty_intensity_roi",
        )
        append_reason(
            hard,
            float(row.roi_robust_range)
            <= float(integrity["roi_robust_range_minimum_exclusive"]),
            "zero_robust_intensity_range",
        )
        append_reason(hard, row.orientation_code not in allowed_orientations, "unexpected_orientation")
        append_reason(
            hard,
            float(row.direction_orthonormal_max_error)
            > float(geometry["direction_orthonormal_max_error"]),
            "nonorthonormal_direction",
        )
        append_reason(
            review,
            float(row.roi_nonpositive_fraction)
            > float(integrity["roi_nonpositive_fraction_review_maximum"]),
            "high_nonpositive_fraction_in_roi",
        )

        fence_applicable = row.protocol_role == "primary"
        outlier_metrics: list[str] = []
        if fence_applicable:
            for metric, fence in fitted_fences[row.modality].items():
                value = float(getattr(row, metric))
                if value < fence["lower"] or value > fence["upper"]:
                    outlier_metrics.append(metric)
            if outlier_metrics:
                review.append("development_fitted_intensity_outlier")
        image_flag_rows.append(
            {
                **row._asdict(),
                "intensity_fence_applicable": fence_applicable,
                "intensity_outlier_metrics": ";".join(outlier_metrics),
                "image_hard_fail": bool(hard),
                "image_review_required": bool(review),
                "image_hard_fail_reasons": ";".join(hard),
                "image_review_reasons": ";".join(review),
            }
        )
    image_flags = pd.DataFrame.from_records(image_flag_rows)

    image_aggregate = image_flags.groupby("case_id", as_index=True).agg(
        image_hard_fail=("image_hard_fail", "max"),
        image_review_required=("image_review_required", "max"),
        image_hard_fail_reasons=(
            "image_hard_fail_reasons",
            lambda values: ";".join(sorted({item for value in values for item in str(value).split(";") if item})),
        ),
        image_review_reasons=(
            "image_review_reasons",
            lambda values: ";".join(sorted({item for value in values for item in str(value).split(";") if item})),
        ),
    )

    case_flag_rows: list[dict[str, Any]] = []
    for row in cases.itertuples(index=False):
        hard: list[str] = []
        review: list[str] = []
        routing: list[str] = []
        append_reason(hard, not bool(row.read_ok), "case_read_error")
        for modality in ["t2w", "adc", "hbv"]:
            fraction = float(getattr(row, f"lesion_inside_{modality}_fov_fraction"))
            append_reason(
                hard,
                fraction < float(geometry["lesion_fov_minimum_fraction"]),
                f"lesion_outside_{modality}_fov",
            )
        if row.protocol_role == "primary":
            append_reason(hard, not bool(row.whole_gland_available), "missing_whole_gland_mask")
            append_reason(
                review,
                not bool(row.lesion_t2w_geometry_equal),
                "lesion_t2w_native_geometry_mismatch",
            )
            append_reason(
                review,
                not bool(row.whole_gland_t2w_geometry_equal),
                "gland_t2w_native_geometry_mismatch",
            )
            append_reason(
                review,
                containment_requires_review(
                    float(row.lesion_inside_gland_or_3mm_fraction), geometry
                ),
                "low_lesion_containment_in_gland_plus_3mm",
            )
            append_reason(
                review,
                min(float(row.gland_inside_adc_fov_fraction), float(row.gland_inside_hbv_fov_fraction))
                < float(geometry["gland_fov_review_minimum_fraction"]),
                "partial_gland_diffusion_fov",
            )
            if not bool(row.zonal_t2w_geometry_equal):
                routing.append("resample_zonal_mask_to_t2w")
        if not bool(row.adc_hbv_geometry_equal):
            routing.append("register_adc_and_hbv_separately")
            registration_strategy = "separate_adc_and_hbv_registration"
        elif bool(row.t2w_adc_geometry_equal) and bool(row.t2w_hbv_geometry_equal):
            registration_strategy = "already_common_native_geometry_verify_only"
        else:
            registration_strategy = "joint_diffusion_to_t2w_registration"

        aggregate = image_aggregate.loc[row.case_id]
        if bool(aggregate.image_hard_fail):
            hard.extend(str(aggregate.image_hard_fail_reasons).split(";"))
        if bool(aggregate.image_review_required):
            review.extend(str(aggregate.image_review_reasons).split(";"))
        hard = sorted({reason for reason in hard if reason})
        review = sorted({reason for reason in review if reason})
        if hard:
            status = "exclude_pre_registration_until_resolved"
        elif review:
            status = "manual_review"
        else:
            status = "pass_automated_qc"
        case_flag_rows.append(
            {
                **row._asdict(),
                "registration_strategy": registration_strategy,
                "routing_actions": ";".join(sorted(set(routing))),
                "hard_fail": bool(hard),
                "review_required": bool(review),
                "hard_fail_reasons": ";".join(hard),
                "review_reasons": ";".join(review),
                "phase2_automated_status": status,
            }
        )
    case_flags = pd.DataFrame.from_records(case_flag_rows)

    thresholds = {
        "qc_protocol": config["qc_protocol"],
        "fit_case_count": int(development["case_id"].nunique()),
        "fit_image_count": int(len(development)),
        "outcomes_used": False,
        "config_sha256": sha256_file(args.config),
        "case_metrics_sha256": sha256_file(case_path),
        "image_metrics_sha256": sha256_file(image_path),
        "fixed_rules": {
            "geometry": geometry,
            "intensity_integrity": integrity,
        },
        "development_fitted_intensity_fences": fitted_fences,
    }
    atomic_json(thresholds, thresholds_path)
    atomic_csv(case_flags, case_flags_path)
    atomic_csv(image_flags, image_flags_path)

    status_counts = (
        case_flags.groupby(["protocol_role", "split_role", "phase2_automated_status"])
        .size()
        .reset_index(name="case_count")
    )
    summary = {
        "qc_protocol_id": config["qc_protocol"]["id"],
        "outcomes_used": False,
        "threshold_fit_scope": "PI-CAI development only",
        "status_counts": json.loads(status_counts.to_json(orient="records")),
        "hard_fail_case_count": int(case_flags["hard_fail"].sum()),
        "review_required_case_count": int(case_flags["review_required"].sum()),
        "separate_adc_hbv_registration_count": int(
            case_flags["registration_strategy"].eq("separate_adc_and_hbv_registration").sum()
        ),
        "visual_review_completion": "pending",
    }
    atomic_json(summary, args.metrics_dir / "phase2_qc_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
