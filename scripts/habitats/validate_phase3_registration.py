#!/usr/bin/env python3
"""Validate phase-3 outputs and maintain an outcome-blinded visual review queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import SimpleITK as sitk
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
DEFAULT_CHECKSUM = PROJECT_ROOT / "configs" / "habitats" / "phase3_registration_v1_2.sha256"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--config-checksum", type=Path, default=DEFAULT_CHECKSUM)
    parser.add_argument("--phase3-dir", type=Path, default=PHASE3_DIR)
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


def as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_geometry(path: Path) -> tuple[Any, ...]:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return (
        reader.GetSize(),
        reader.GetSpacing(),
        reader.GetOrigin(),
        reader.GetDirection(),
    )


def build_markdown(queue: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Revisión visual ciega — Fase 3",
        "",
        "Todos los outliers del registro y una muestra determinista de controles, sin desenlaces.",
        "Rojo: lesión. Verde: próstata. La fusión RGB usa T2W/ADC/HBV.",
        "",
    ]
    for row in queue.sort_values(["review_priority", "case_id"]).itertuples():
        reasons = "; ".join(
            value
            for value in [str(row.phase3_hard_fail_reasons), str(row.phase3_review_reasons)]
            if value and value != "nan"
        )
        overlay = PROJECT_ROOT / str(row.overlay_path)
        lines.extend(
            [
                f"## {row.case_id}",
                "",
                f"- Alcance: `{row.review_scope}`",
                f"- Estado automático: `{row.phase3_automated_status}`",
                f"- Motivos: `{reasons}`",
                f"- Cobertura multimodal: `{float(row.lesion_inside_multimodal_fov_fraction):.4f}`",
                f"- Estado visual: `{row.review_status}`",
                f"- Decisión: `{row.review_decision}`",
                f"- Notas: {row.review_notes}",
                "",
                f"![QC post-registro {row.case_id}]({overlay})",
                "",
            ]
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = {
        "metrics": args.phase3_dir / "registration_metrics.csv",
        "summary": args.phase3_dir / "registration_summary.json",
        "thresholds": args.phase3_dir / "phase3_qc_thresholds.json",
        "flags": args.phase3_dir / "registration_qc_flags.csv",
        "qc_summary": args.phase3_dir / "phase3_qc_summary.json",
        "overlays": args.phase3_dir / "postregistration_visual_review_queue.csv",
    }
    require(all(path.is_file() for path in paths.values()), "Missing phase-3 artifacts")
    expected_hash = args.config_checksum.read_text(encoding="utf-8").split()[0]
    require(sha256_file(args.config) == expected_hash, "Phase-3 config checksum mismatch")

    metrics = pd.read_csv(paths["metrics"])
    flags = pd.read_csv(paths["flags"])
    overlays = pd.read_csv(paths["overlays"])
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    thresholds = json.loads(paths["thresholds"].read_text(encoding="utf-8"))
    qc_summary = json.loads(paths["qc_summary"].read_text(encoding="utf-8"))
    for name, frame in [("metrics", metrics), ("flags", flags), ("overlays", overlays)]:
        require(len(frame) == 440, f"{name} does not have 440 rows")
        require(frame["case_id"].nunique() == 440, f"Duplicate case in {name}")
    ids = set(metrics["case_id"])
    require(set(flags["case_id"]) == ids == set(overlays["case_id"]), "Case coverage mismatch")
    require(int(metrics["split_role"].eq("development").sum()) == 339, "Development count changed")
    require(
        int(metrics["protocol_role"].eq("external_technical").sum()) == 101,
        "External count changed",
    )
    require(not metrics["split_role"].eq("locked_test").any(), "Locked test was processed")
    require(as_bool(metrics["success"]).all(), "A registration execution failed")
    require(as_bool(metrics["exact_geometry_all_outputs"]).all(), "Reported common geometry mismatch")
    require(as_bool(overlays["render_ok"]).all(), "An overlay failed")
    require(summary["outcomes_used"] is False, "Registration summary reports outcome use")
    require(thresholds["outcomes_used"] is False, "QC thresholds report outcome use")
    require(qc_summary["outcomes_used"] is False, "QC summary reports outcome use")
    require(thresholds["config_sha256"] == expected_hash, "QC threshold config mismatch")
    require(
        thresholds["registration_metrics_sha256"] == sha256_file(paths["metrics"]),
        "QC threshold metrics mismatch",
    )
    forbidden = {"case_ISUP", "aggressive_csPCa", "high_grade_csPCa"}
    require(not (forbidden & set(metrics.columns)), "Outcome leaked into registration metrics")

    missing_outputs: list[str] = []
    geometry_errors: list[str] = []
    for row in metrics.itertuples(index=False):
        image_paths = [
            PROJECT_ROOT / str(getattr(row, f"output_{name}_path"))
            for name in ["t2w", "adc", "hbv", "lesion", "valid"]
        ]
        transform_paths = [
            PROJECT_ROOT / str(getattr(row, f"output_{name}_path"))
            for name in ["adc_transform", "hbv_transform"]
        ]
        absent = [str(path) for path in image_paths + transform_paths if not path.is_file()]
        if absent:
            missing_outputs.extend(absent)
            continue
        geometries = [read_geometry(path) for path in image_paths]
        if any(geometry != geometries[0] for geometry in geometries[1:]):
            geometry_errors.append(row.case_id)
        for path in transform_paths:
            sitk.ReadTransform(str(path))
    require(not missing_outputs, f"Missing output files: {missing_outputs[:5]}")
    require(not geometry_errors, f"Independent geometry mismatch: {geometry_errors[:5]}")

    flags["phase3_hard_fail"] = as_bool(flags["phase3_hard_fail"])
    flags["phase3_review_required"] = as_bool(flags["phase3_review_required"])
    flagged = flags.loc[flags["phase3_hard_fail"] | flags["phase3_review_required"]].copy()
    flagged["review_scope"] = "automated_flag"
    flagged["review_priority"] = 1
    visual_settings = config["quality_control"].get("visual_review", {})
    supplemental_ids = set(visual_settings.get("supplemental_case_ids", []))
    require(
        supplemental_ids <= ids,
        f"Unknown supplemental visual-review cases: {sorted(supplemental_ids - ids)[:5]}",
    )
    supplemental = flags.loc[
        flags["case_id"].isin(supplemental_ids)
        & ~flags["case_id"].isin(flagged["case_id"])
    ].copy()
    supplemental["review_scope"] = "prior_rigid_candidate_outlier"
    supplemental["review_priority"] = 1
    supplemental["phase3_review_reasons"] = str(
        visual_settings.get("supplemental_reason", "prior_rigid_candidate_outlier")
    )
    passed = flags.loc[
        flags["phase3_automated_status"].eq("pass_automated_qc")
        & ~flags["case_id"].isin(supplemental_ids)
    ].copy()
    passed["sampling_key"] = passed["case_id"].map(
        lambda case_id: hashlib.sha256(f"43|{case_id}".encode("utf-8")).hexdigest()
    )
    audit = (
        passed.sort_values("sampling_key")
        .groupby(["protocol_role", "annotation_variant"], group_keys=False, dropna=False)
        .head(5)
        .drop(columns="sampling_key")
        .copy()
    )
    require(len(audit) == 15, "Expected 15 deterministic phase-3 controls")
    audit["review_scope"] = "deterministic_pass_audit_sample"
    audit["review_priority"] = 2
    queue = pd.concat([flagged, supplemental, audit], ignore_index=True)
    require(not queue["case_id"].duplicated().any(), "Duplicate visual review case")
    queue = queue.merge(
        overlays[["case_id", "overlay_path"]], on="case_id", how="left", validate="one_to_one"
    )
    queue_path = args.phase3_dir / "blinded_postregistration_review_queue.csv"
    preserve = [
        "case_id",
        "review_status",
        "review_decision",
        "reviewer",
        "review_notes",
        "review_date",
    ]
    if queue_path.is_file():
        previous = pd.read_csv(queue_path)
        available = [column for column in preserve if column in previous.columns]
        queue = queue.merge(previous[available], on="case_id", how="left", validate="one_to_one")
    for column, default in [
        ("review_status", "unreviewed"),
        ("review_decision", ""),
        ("reviewer", ""),
        ("review_notes", ""),
        ("review_date", ""),
    ]:
        if column not in queue:
            queue[column] = default
        queue[column] = queue[column].fillna(default)
    columns = [
        "case_id",
        "protocol_role",
        "split_role",
        "annotation_variant",
        "review_scope",
        "review_priority",
        "phase3_automated_status",
        "phase3_hard_fail_reasons",
        "phase3_review_reasons",
        "lesion_inside_multimodal_fov_fraction",
        "adc_metric_improvement",
        "hbv_metric_improvement",
        "overlay_path",
        "review_status",
        "review_decision",
        "reviewer",
        "review_notes",
        "review_date",
    ]
    temporary = queue_path.with_suffix(queue_path.suffix + ".tmp")
    queue[columns].sort_values(["review_priority", "case_id"]).to_csv(
        temporary, index=False, lineterminator="\n"
    )
    os.replace(temporary, queue_path)
    build_markdown(queue, args.phase3_dir / "blinded_postregistration_review.md")

    pending = int(queue["review_status"].eq("unreviewed").sum())
    second_reader = int(queue["review_status"].eq("escalated_second_reader").sum())
    overall = (
        "PENDING_BLINDED_VISUAL_REVIEW"
        if pending
        else "PENDING_SECOND_READER"
        if second_reader
        else "PASS"
    )
    report = {
        "automated_validation": "PASS",
        "overall_phase3_status": overall,
        "outcomes_used": False,
        "counts": {
            "selected_cases": 440,
            "development_cases": 339,
            "external_cases": 101,
            "locked_test_cases": 0,
            "hard_fail_cases": int(flags["phase3_hard_fail"].sum()),
            "review_required_cases": int(flags["phase3_review_required"].sum()),
            "supplemental_prior_rigid_outlier_cases": int(len(supplemental)),
            "audit_sample_cases": int(len(audit)),
            "visual_review_queue_cases": int(len(queue)),
            "visual_reviews_completed": int(queue["review_status"].eq("completed").sum()),
            "pending_unreviewed": pending,
            "pending_second_reader": second_reader,
        },
        "hashes": {
            "registration_config_sha256": expected_hash,
            "registration_metrics_sha256": sha256_file(paths["metrics"]),
            "registration_flags_sha256": sha256_file(paths["flags"]),
        },
    }
    atomic_json(report, args.phase3_dir / "phase3_validation.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
