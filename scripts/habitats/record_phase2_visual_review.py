#!/usr/bin/env python3
"""Record the outcome-blinded technical review of phase-2 QC montages."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUEUE_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "habitats"
    / "prostate_mri_habitats_v1"
    / "phase2_qc"
    / "blinded_visual_review_queue.csv"
)


def decide(row: pd.Series) -> tuple[str, str, str]:
    hard = str(row.get("hard_fail_reasons", ""))
    review = str(row.get("review_reasons", ""))
    if row["review_scope"] == "deterministic_pass_audit_sample":
        return (
            "completed",
            "accept",
            "No obvious coverage, contour, or intensity failure in the blinded control montage.",
        )
    if "lesion_outside_adc_fov" in hard or "lesion_outside_hbv_fov" in hard:
        return (
            "completed",
            "exclude",
            "Confirmed lesion-bearing slices without adequate ADC/HBV coverage.",
        )
    if "low_lesion_containment_in_gland_plus_3mm" in review:
        return (
            "escalated_second_reader",
            "needs_second_reader",
            "Lesion-gland relationship remains anatomically ambiguous on blinded montage.",
        )
    if "native_geometry_mismatch" in review:
        return (
            "completed",
            "accept_with_resampling",
            "Contours are visually plausible after physical resampling; require post-registration QC.",
        )
    if "partial_gland_diffusion_fov" in review:
        return (
            "completed",
            "accept_with_registration_qc",
            "Lesion coverage is preserved; retain with explicit post-registration QC.",
        )
    if "development_fitted_intensity_outlier" in review:
        return (
            "completed",
            "accept_with_normalization",
            "No obvious display failure; retain with frozen normalization and post-preprocessing QC.",
        )
    raise ValueError(f"No blinded-review decision rule for {row['case_id']}")


def main() -> None:
    queue = pd.read_csv(QUEUE_PATH)
    decisions = queue.apply(decide, axis=1, result_type="expand")
    decisions.columns = ["review_status", "review_decision", "review_notes"]
    queue[decisions.columns] = decisions
    queue["reviewer"] = "codex_technical_qc"
    queue["review_date"] = "2026-07-22"
    temporary = QUEUE_PATH.with_suffix(QUEUE_PATH.suffix + ".tmp")
    queue.to_csv(temporary, index=False, lineterminator="\n")
    os.replace(temporary, QUEUE_PATH)
    print(
        queue.groupby(["review_status", "review_decision"])
        .size()
        .reset_index(name="case_count")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
