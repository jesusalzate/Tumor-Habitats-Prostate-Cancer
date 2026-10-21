#!/usr/bin/env python3
"""Validate the frozen phase-1 case, split, mask, and lesion manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "habitats" / "protocol_v1.yaml"
DEFAULT_DATA_ROOT = Path(os.environ.get("PICAI_DATA_ROOT", "/projects/ceib/data_picai"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    protocol_id = protocol["protocol"]["id"]
    output_dir = args.output_dir or PROJECT_ROOT / "artifacts" / "habitats" / protocol_id

    paths = {
        "case_manifest": output_dir / "case_manifest.csv",
        "splits": output_dir / "splits.json",
        "manifest_summary": output_dir / "manifest_summary.json",
        "lesion_manifest": output_dir / "lesion_manifest.csv",
        "case_mask_qc": output_dir / "case_mask_qc.csv",
        "mask_exclusions": output_dir / "mask_exclusions.csv",
        "lesion_summary": output_dir / "lesion_summary.json",
    }
    missing_outputs = [name for name, path in paths.items() if not path.is_file()]
    require(not missing_outputs, f"Missing phase-1 outputs: {missing_outputs}")

    cases = pd.read_csv(paths["case_manifest"])
    lesions = pd.read_csv(paths["lesion_manifest"])
    qc = pd.read_csv(paths["case_mask_qc"])
    splits = json.loads(paths["splits"].read_text(encoding="utf-8"))
    case_summary = json.loads(paths["manifest_summary"].read_text(encoding="utf-8"))
    lesion_summary = json.loads(paths["lesion_summary"].read_text(encoding="utf-8"))

    require(not cases["case_id"].duplicated().any(), "case_id is not unique")
    require(not lesions["lesion_key"].duplicated().any(), "lesion_key is not unique")
    require(len(cases) == 1658, f"Expected 1658 metadata rows, found {len(cases)}")

    selected = cases.loc[
        cases["metadata_eligible"].astype(bool)
        & cases["protocol_role"].isin(["primary", "external_technical"])
    ].copy()
    primary = selected.loc[selected["protocol_role"].eq("primary")].copy()
    external = selected.loc[selected["protocol_role"].eq("external_technical")].copy()
    require(len(primary) == 425, f"Expected 425 primary cases, found {len(primary)}")
    require(len(external) == 101, f"Expected 101 external cases, found {len(external)}")

    primary_variants = primary["annotation_variant"].value_counts().to_dict()
    require(
        primary_variants == {"legacy_resampled": 220, "pooch25": 205},
        f"Unexpected primary variants: {primary_variants}",
    )
    pooch = primary.loc[primary["annotation_variant"].eq("pooch25")]
    require(pooch["annotation_source"].eq("human").all(), "Pooch25 is not marked human")
    require(
        pooch["lesion_mask_path"].str.contains("/human_expert/Pooch25/", regex=False).all(),
        "A Pooch25 path does not contain the expected provenance token",
    )
    require(
        external["lesion_mask_path"].str.match(r"data/prostate158/\d{3}/").all(),
        "A Prostate158 path does not use a zero-padded subject directory",
    )
    require(
        external["lesion_mask_path"].str.endswith("/adc_tumor_reader1.nii.gz").all(),
        "Prostate158 must use the reader-1 ADC tumor delineation",
    )
    require(
        external["whole_gland_path"].str.endswith("/t2_anatomy_reader1.nii.gz").all(),
        "Prostate158 must use the reader-1 T2 anatomy delineation",
    )

    required_inputs = ["t2w_path", "adc_path", "hbv_path", "lesion_mask_path"]
    missing_input_paths: list[dict[str, str]] = []
    for row in selected.itertuples(index=False):
        for column in required_inputs:
            relative_path = str(getattr(row, column))
            if not (args.data_root / relative_path).is_file():
                missing_input_paths.append(
                    {"case_id": str(row.case_id), "field": column, "path": relative_path}
                )
    require(not missing_input_paths, f"Missing required input files: {missing_input_paths[:10]}")

    assignments = splits["assignments"]
    assignment_by_case: dict[str, tuple[str, Any, str]] = {}
    for assignment in assignments:
        for case_id in assignment["case_ids"]:
            require(case_id not in assignment_by_case, f"Duplicate split assignment: {case_id}")
            assignment_by_case[case_id] = (
                assignment["split_role"],
                assignment["cv_fold"],
                assignment["patient_key"],
            )
    require(
        set(assignment_by_case) == set(primary["case_id"]),
        "Split manifest does not exactly cover the primary cohort",
    )
    for row in primary.itertuples(index=False):
        split_role, cv_fold, patient_key = assignment_by_case[row.case_id]
        require(split_role == row.split_role, f"Split mismatch for {row.case_id}")
        require(patient_key == row.patient_key, f"Patient mismatch for {row.case_id}")
        if split_role == "development":
            require(int(cv_fold) == int(row.cv_fold), f"Fold mismatch for {row.case_id}")
        else:
            require(cv_fold is None and pd.isna(row.cv_fold), f"Test fold is not null: {row.case_id}")

    development_patients = set(primary.loc[primary["split_role"].eq("development"), "patient_key"])
    test_patients = set(primary.loc[primary["split_role"].eq("locked_test"), "patient_key"])
    require(not development_patients & test_patients, "Patient leakage between development and test")
    require(len(development_patients) == 340, "Unexpected development patient count")
    require(len(test_patients) == 85, "Unexpected locked-test patient count")
    require(
        set(primary.loc[primary["split_role"].eq("development"), "cv_fold"].astype(int))
        == {0, 1, 2, 3, 4},
        "Development folds are incomplete",
    )

    selected_case_ids = set(selected["case_id"])
    require(set(qc["case_id"]) == selected_case_ids, "Mask QC does not cover selected cases")
    require(qc["mask_exists"].astype(bool).all(), "A selected mask is missing")
    require(qc["mask_read_ok"].astype(bool).all(), "A selected mask could not be read")
    require(qc["mask_nonempty"].astype(bool).all(), "A selected mask is empty")
    require(qc["error"].fillna("").eq("").all(), "Mask QC contains errors")
    require(
        qc["unsupported_positive_labels"].fillna("").eq("").all(),
        "A legacy mask contains unsupported positive labels",
    )
    require(set(lesions["case_id"]) == selected_case_ids, "A selected case has no lesion component")
    require(set(lesions["case_id"]).issubset(selected_case_ids), "A lesion belongs to an unselected case")
    lesion_counts = lesions.groupby("case_id").size()
    qc_counts = qc.set_index("case_id")["lesion_count"].astype(int)
    require(lesion_counts.equals(qc_counts.loc[lesion_counts.index]), "QC lesion counts disagree")

    legacy_lesions = lesions.loc[lesions["annotation_variant"].eq("legacy_resampled")]
    pooch_lesions = lesions.loc[lesions["annotation_variant"].eq("pooch25")]
    require(
        set(legacy_lesions["lesion_ISUP"].dropna().astype(int)).issubset({2, 3, 4, 5}),
        "Legacy lesion labels fall outside ISUP 2-5",
    )
    require(pooch_lesions["lesion_ISUP"].isna().all(), "Binary Pooch25 lesions gained an ISUP label")

    require(
        case_summary["case_manifest_sha256"] == sha256_file(paths["case_manifest"]),
        "Case manifest hash mismatch",
    )
    require(
        case_summary["split_manifest_sha256"] == sha256_file(paths["splits"]),
        "Split manifest hash mismatch",
    )
    require(
        lesion_summary["lesion_manifest_sha256"] == sha256_file(paths["lesion_manifest"]),
        "Lesion manifest hash mismatch",
    )
    require(
        case_summary["protocol_sha256"] == sha256_file(args.protocol),
        "Protocol hash mismatch",
    )

    primary_lesions = lesions.loc[lesions["protocol_role"].eq("primary")]
    external_lesions = lesions.loc[lesions["protocol_role"].eq("external_technical")]
    report = {
        "status": "PASS",
        "protocol_id": protocol_id,
        "checks": {
            "unique_case_and_lesion_ids": True,
            "required_input_files_exist": True,
            "split_patient_leakage": False,
            "split_assignments_match": True,
            "pooch25_annotation_source": "human",
            "all_selected_masks_readable_and_nonempty": True,
            "manifest_hashes_match": True,
        },
        "counts": {
            "metadata_rows": int(len(cases)),
            "selected_cases": int(len(selected)),
            "primary_cases": int(len(primary)),
            "external_technical_cases": int(len(external)),
            "development_patients": int(len(development_patients)),
            "locked_test_patients": int(len(test_patients)),
            "lesions_total": int(len(lesions)),
            "primary_lesions": int(len(primary_lesions)),
            "external_technical_lesions": int(len(external_lesions)),
            "primary_voxel_eligible": int(
                primary_lesions["primary_voxel_eligible_native_proxy"].sum()
            ),
            "primary_texture_eligible": int(
                primary_lesions["texture_eligible_native_proxy"].sum()
            ),
        },
        "hashes": {
            "protocol_sha256": sha256_file(args.protocol),
            "case_manifest_sha256": sha256_file(paths["case_manifest"]),
            "splits_sha256": sha256_file(paths["splits"]),
            "lesion_manifest_sha256": sha256_file(paths["lesion_manifest"]),
        },
    }
    write_json(report, output_dir / "phase1_validation.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
