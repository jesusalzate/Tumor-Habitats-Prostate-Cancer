#!/usr/bin/env python3
"""Validate automated phase-2 QC and build an outcome-blinded review queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE1_DIR = PROJECT_ROOT / "artifacts" / "habitats" / "prostate_mri_habitats_v1"
QC_DIR = PHASE1_DIR / "phase2_qc"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "habitats" / "phase2_qc_v1_1.yaml"
DEFAULT_CONFIG_CHECKSUM = (
    PROJECT_ROOT / "configs" / "habitats" / "phase2_qc_v1_1.sha256"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-checksum", type=Path, default=DEFAULT_CONFIG_CHECKSUM)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def build_review_markdown(flagged: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Revisión visual ciega — Fase 2",
        "",
        "Esta cola contiene todos los casos señalados y una muestra de control determinista, sin desenlaces.",
        "Rojo: lesión. Verde: glándula. ADC/HBV se muestran por coordenadas físicas, antes del registro.",
        "No usar ISUP ni otras variables clínicas durante la revisión.",
        "",
        "Para cada caso registrar `accept`, `exclude`, `repeat_registration` o `needs_second_reader` en `visual_review_queue.csv`.",
        "",
    ]
    for row in flagged.sort_values(
        ["review_priority", "case_id"], ascending=[True, True]
    ).itertuples():
        reasons = "; ".join(
            value
            for value in [str(row.hard_fail_reasons), str(row.review_reasons)]
            if value and value != "nan"
        )
        overlay = PROJECT_ROOT / str(row.overlay_path)
        lines.extend(
            [
                f"## {row.case_id}",
                "",
                f"- Estado automático: `{row.phase2_automated_status}`",
                f"- Alcance de revisión: `{row.review_scope}`",
                f"- Motivos: `{reasons}`",
                f"- Estado visual: `{row.review_status}`",
                f"- Decisión visual: `{row.review_decision}`",
                f"- Notas: {row.review_notes}",
                "",
                f"![Overlay QC de {row.case_id}]({overlay})",
                "",
            ]
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    required_paths = {
        "case_manifest": PHASE1_DIR / "case_manifest.csv",
        "case_metrics": QC_DIR / "case_qc_metrics.csv",
        "image_metrics": QC_DIR / "image_qc_metrics.csv",
        "case_flags": QC_DIR / "case_qc_flags.csv",
        "image_flags": QC_DIR / "image_qc_flags.csv",
        "thresholds": QC_DIR / "phase2_qc_thresholds.json",
        "summary": QC_DIR / "phase2_qc_summary.json",
        "visual_queue": QC_DIR / "visual_review_queue.csv",
    }
    missing = [name for name, path in required_paths.items() if not path.is_file()]
    require(not missing, f"Missing phase-2 artifacts: {missing}")

    manifest = pd.read_csv(required_paths["case_manifest"])
    selected = manifest.loc[
        manifest["metadata_eligible"].astype(bool)
        & manifest["protocol_role"].isin(["primary", "external_technical"])
    ]
    case_metrics = pd.read_csv(required_paths["case_metrics"])
    image_metrics = pd.read_csv(required_paths["image_metrics"])
    case_flags = pd.read_csv(required_paths["case_flags"])
    image_flags = pd.read_csv(required_paths["image_flags"])
    visual_queue = pd.read_csv(required_paths["visual_queue"])
    thresholds = json.loads(required_paths["thresholds"].read_text(encoding="utf-8"))
    summary = json.loads(required_paths["summary"].read_text(encoding="utf-8"))

    selected_ids = set(selected["case_id"])
    require(len(selected_ids) == 526, "Expected 526 selected cases")
    for name, frame in [
        ("case metrics", case_metrics),
        ("case flags", case_flags),
        ("visual queue", visual_queue),
    ]:
        require(len(frame) == 526, f"{name} does not have 526 rows")
        require(not frame["case_id"].duplicated().any(), f"Duplicate case in {name}")
        require(set(frame["case_id"]) == selected_ids, f"{name} case coverage mismatch")

    require(len(image_metrics) == 1578, "Expected 1578 image metric rows")
    require(len(image_flags) == 1578, "Expected 1578 image flag rows")
    require(
        not image_metrics.duplicated(["case_id", "modality"]).any(),
        "Duplicate case/modality image metric",
    )
    require(
        set(image_metrics["modality"]) == {"t2w", "adc", "hbv"},
        "Unexpected or missing modality",
    )
    require(case_metrics["read_ok"].astype(bool).all(), "A case failed image reading")

    forbidden = {"case_ISUP", "aggressive_csPCa", "high_grade_csPCa"}
    for name, frame in [
        ("case_metrics", case_metrics),
        ("image_metrics", image_metrics),
        ("case_flags", case_flags),
        ("image_flags", image_flags),
        ("visual_queue", visual_queue),
    ]:
        require(not (forbidden & set(frame.columns)), f"Outcome leaked into {name}")

    expected_config_hash = args.config_checksum.read_text(encoding="utf-8").split()[0]
    actual_config_hash = sha256_file(args.config)
    require(expected_config_hash == actual_config_hash, "Frozen QC config checksum mismatch")
    require(thresholds["config_sha256"] == actual_config_hash, "Threshold config hash mismatch")
    require(
        thresholds["case_metrics_sha256"] == sha256_file(required_paths["case_metrics"]),
        "Case metric hash mismatch",
    )
    require(
        thresholds["image_metrics_sha256"] == sha256_file(required_paths["image_metrics"]),
        "Image metric hash mismatch",
    )
    require(thresholds["fit_case_count"] == 340, "Thresholds were not fit on 340 cases")
    require(thresholds["outcomes_used"] is False, "Threshold fitting reports outcome access")
    require(summary["outcomes_used"] is False, "QC summary reports outcome access")

    primary_image_flags = image_flags.loc[image_flags["protocol_role"].eq("primary")]
    external_image_flags = image_flags.loc[image_flags["protocol_role"].eq("external_technical")]
    require(
        primary_image_flags["intensity_fence_applicable"].astype(bool).all(),
        "PI-CAI intensity fence was not applied consistently",
    )
    require(
        not external_image_flags["intensity_fence_applicable"].astype(bool).any(),
        "PI-CAI intensity fence leaked into the external domain",
    )

    require(visual_queue["render_ok"].astype(bool).all(), "An overlay failed to render")
    require(visual_queue["review_status"].eq("unreviewed").all(), "Unexpected review state")
    missing_overlays = [
        relative
        for relative in visual_queue["overlay_path"]
        if not (PROJECT_ROOT / str(relative)).is_file()
        or (PROJECT_ROOT / str(relative)).stat().st_size == 0
    ]
    require(not missing_overlays, f"Missing/empty overlays: {missing_overlays[:5]}")

    flagged = case_flags.loc[
        case_flags["hard_fail"].astype(bool) | case_flags["review_required"].astype(bool)
    ].copy()
    flagged["review_scope"] = "automated_flag"
    flagged["review_priority"] = 1

    passed = case_flags.loc[case_flags["phase2_automated_status"].eq("pass_automated_qc")].copy()
    passed["sampling_key"] = passed["case_id"].map(
        lambda case_id: hashlib.sha256(f"42|{case_id}".encode("utf-8")).hexdigest()
    )
    audit_sample = (
        passed.sort_values("sampling_key")
        .groupby(
            ["protocol_role", "split_role", "annotation_variant"],
            dropna=False,
            group_keys=False,
        )
        .head(5)
        .drop(columns="sampling_key")
        .copy()
    )
    audit_sample["review_scope"] = "deterministic_pass_audit_sample"
    audit_sample["review_priority"] = 2
    review_cases = pd.concat([flagged, audit_sample], ignore_index=True)
    require(not review_cases["case_id"].duplicated().any(), "Duplicate visual review case")
    require(len(audit_sample) == 25, "Expected 25 cases in the deterministic audit sample")
    review_cases = review_cases.merge(
        visual_queue[["case_id", "overlay_path"]], on="case_id", how="left", validate="one_to_one"
    )
    review_queue_path = QC_DIR / "blinded_visual_review_queue.csv"
    preserved_columns = [
        "case_id",
        "review_status",
        "review_decision",
        "reviewer",
        "review_notes",
        "review_date",
    ]
    if review_queue_path.is_file():
        previous = pd.read_csv(review_queue_path)
        available = [column for column in preserved_columns if column in previous.columns]
        review_cases = review_cases.merge(
            previous[available], on="case_id", how="left", validate="one_to_one"
        )
    for column, default in [
        ("review_status", "unreviewed"),
        ("review_decision", ""),
        ("reviewer", ""),
        ("review_notes", ""),
        ("review_date", ""),
    ]:
        if column not in review_cases:
            review_cases[column] = default
        review_cases[column] = review_cases[column].fillna(default)
    review_columns = [
        "case_id",
        "review_scope",
        "review_priority",
        "phase2_automated_status",
        "hard_fail_reasons",
        "review_reasons",
        "registration_strategy",
        "routing_actions",
        "overlay_path",
        "review_status",
        "review_decision",
        "reviewer",
        "review_notes",
        "review_date",
    ]
    temporary_queue = QC_DIR / "blinded_visual_review_queue.csv.tmp"
    review_cases[review_columns].sort_values(["review_priority", "case_id"]).to_csv(
        temporary_queue, index=False, lineterminator="\n"
    )
    os.replace(temporary_queue, review_queue_path)
    build_review_markdown(review_cases, QC_DIR / "blinded_visual_review.md")

    pending_unreviewed = int(review_cases["review_status"].eq("unreviewed").sum())
    pending_second_reader = int(
        review_cases["review_status"].eq("escalated_second_reader").sum()
    )
    if pending_unreviewed:
        overall_status = "PENDING_BLINDED_VISUAL_REVIEW"
    elif pending_second_reader:
        overall_status = "PENDING_SECOND_READER"
    else:
        overall_status = "PASS"
    summary["visual_review_completion"] = (
        "completed" if overall_status == "PASS" else "pending"
    )
    summary["overall_phase2_status"] = overall_status
    atomic_json(summary, required_paths["summary"])
    report = {
        "automated_validation": "PASS",
        "overall_phase2_status": overall_status,
        "outcomes_used": False,
        "counts": {
            "selected_cases": 526,
            "image_metric_rows": 1578,
            "overlays_rendered": 526,
            "hard_fail_cases": int(case_flags["hard_fail"].astype(bool).sum()),
            "review_flagged_cases": int(flagged["case_id"].nunique()),
            "audit_sample_cases": int(len(audit_sample)),
            "technical_reviews_completed": int(
                review_cases["review_status"].eq("completed").sum()
            ),
            "pending_unreviewed": pending_unreviewed,
            "pending_second_reader": pending_second_reader,
        },
        "hashes": {
            "qc_config_sha256": actual_config_hash,
            "case_metrics_sha256": sha256_file(required_paths["case_metrics"]),
            "image_metrics_sha256": sha256_file(required_paths["image_metrics"]),
            "case_flags_sha256": sha256_file(required_paths["case_flags"]),
            "image_flags_sha256": sha256_file(required_paths["image_flags"]),
        },
    }
    atomic_json(report, QC_DIR / "phase2_validation.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
