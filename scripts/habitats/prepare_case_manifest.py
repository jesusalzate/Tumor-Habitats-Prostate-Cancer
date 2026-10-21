#!/usr/bin/env python3
"""Build the normalized case manifest and frozen patient-level splits.

This stage only reads tabular metadata. It deliberately does not open images or
masks; mask inspection and lesion enumeration are handled by
``enumerate_lesion_manifest.py`` after the case manifest has passed validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "artifacts" / "dataset_prostate.csv"
DEFAULT_PROTOCOL = PROJECT_ROOT / "configs" / "habitats" / "protocol_v1.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing manifest and split file. Use only before test access.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_identifier(value: Any) -> str | None:
    """Normalize identifiers read by pandas without introducing ``.0``."""

    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    return text or None


def derive_annotation_provenance(mask_path: Any) -> tuple[str, str, str]:
    """Derive source from the path; legacy CSV flags are intentionally ignored."""

    path = str(mask_path or "").replace("\\", "/")
    lowered = path.lower()
    if "/human_expert/pooch25/" in lowered:
        return "human", "pooch25", "binary"
    if "/human_expert/resampled/" in lowered:
        return "human", "legacy_resampled", "isup_multiclass_2_to_5"
    if "/human_expert/" in lowered:
        return "human", "other_human", "unknown"
    if "/prostate158/" in lowered:
        return "human", "prostate158_reader1", "binary"
    if "/ai/" in lowered:
        return "ai", "ai_other", "binary_or_probability"
    return "unknown", "unknown", "unknown"


def derive_cohort(mask_path: Any, study_id: Any) -> str:
    path = str(mask_path or "").replace("\\", "/").lower()
    if "/prostate158/" in path:
        return "prostate158"
    if "/labels/" in path or not pd.isna(study_id):
        return "picai"
    return "unknown"


def normalize_relative_path(value: Any, cohort_id: str) -> Any:
    """Normalize dataset-specific path conventions without touching the files."""

    if pd.isna(value):
        return value
    path = str(value).replace("\\", "/")
    if cohort_id == "prostate158":
        match = re.search(r"(^|/)data/prostate158/(\d+)(/|$)", path)
        if match:
            padded = f"{int(match.group(2)):03d}"
            start, end = match.span(2)
            path = path[:start] + padded + path[end:]
    return path


def _present(value: Any) -> bool:
    return not pd.isna(value) and bool(str(value).strip())


def normalize_cases(raw: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    for input_row_index, row in raw.iterrows():
        raw_mask_path = row.get("csPCa_lesion_delineation_path")
        cohort_id = derive_cohort(raw_mask_path, row.get("study_id"))
        mask_path = normalize_relative_path(raw_mask_path, cohort_id)
        if cohort_id == "prostate158":
            mask_path = str(
                Path(str(mask_path)).parent
                / "adc_tumor_reader1.nii.gz"
            )
        patient_id = clean_identifier(row.get("patient_id"))
        if patient_id is None:
            patient_id = f"missing_patient_{input_row_index:05d}"

        raw_study_id = clean_identifier(row.get("study_id"))
        if raw_study_id is None and cohort_id == "prostate158":
            study_id = f"p158_{patient_id}"
            study_id_source = "synthetic_prostate158"
        elif raw_study_id is None:
            study_id = f"missing_study_{input_row_index:05d}"
            study_id_source = "synthetic_missing"
        else:
            study_id = raw_study_id
            study_id_source = "original"

        annotation_source, annotation_variant, mask_encoding = (
            derive_annotation_provenance(mask_path)
        )
        case_cspca = int(row.get("case_csPCa", 0))
        case_isup = row.get("case_ISUP")

        patient_key = f"{cohort_id}__{patient_id}"
        case_id = f"{cohort_id}__{patient_id}__{study_id}"

        normalized_t2w_path = normalize_relative_path(row.get("t2w_path"), cohort_id)
        normalized_adc_path = normalize_relative_path(row.get("adc_path"), cohort_id)
        normalized_hbv_path = normalize_relative_path(row.get("hbv_path"), cohort_id)
        normalized_whole_gland_path = normalize_relative_path(
            row.get("whole_gland_path"), cohort_id
        )
        if cohort_id == "prostate158":
            normalized_whole_gland_path = str(
                Path(str(normalized_t2w_path)).parent
                / "t2_anatomy_reader1.nii.gz"
            )
        required_paths = {
            "t2w": normalized_t2w_path,
            "adc": normalized_adc_path,
            "hbv": normalized_hbv_path,
            "mask": mask_path,
        }
        missing_paths = [name for name, value in required_paths.items() if not _present(value)]

        if (
            cohort_id == "picai"
            and case_cspca == 1
            and annotation_source == "human"
            and annotation_variant in {"legacy_resampled", "pooch25"}
        ):
            protocol_role = "primary"
        elif cohort_id == "prostate158" and case_cspca == 1:
            protocol_role = "external_technical"
        else:
            protocol_role = "not_in_scope"

        exclusion_reasons: list[str] = []
        if protocol_role != "not_in_scope" and missing_paths:
            exclusion_reasons.append("missing_required_path:" + ",".join(missing_paths))
        if cohort_id == "unknown":
            exclusion_reasons.append("unknown_cohort")
        if patient_id.startswith("missing_patient_"):
            exclusion_reasons.append("missing_patient_id")

        metadata_eligible = protocol_role != "not_in_scope" and not exclusion_reasons
        aggressive = (
            int(float(case_isup) >= 3)
            if protocol_role == "primary" and not pd.isna(case_isup)
            else pd.NA
        )
        high_grade = (
            int(float(case_isup) >= 4)
            if protocol_role == "primary" and not pd.isna(case_isup)
            else pd.NA
        )

        records.append(
            {
                "input_row_index": int(input_row_index),
                "cohort_id": cohort_id,
                "patient_id": patient_id,
                "study_id": study_id,
                "study_id_source": study_id_source,
                "patient_key": patient_key,
                "case_id": case_id,
                "protocol_role": protocol_role,
                "metadata_eligible": bool(metadata_eligible),
                "metadata_exclusion_reasons": ";".join(exclusion_reasons),
                "case_csPCa": case_cspca,
                "case_ISUP": case_isup,
                "aggressive_csPCa": aggressive,
                "high_grade_csPCa": high_grade,
                "annotation_source": annotation_source,
                "annotation_variant": annotation_variant,
                "mask_encoding": mask_encoding,
                "legacy_human_delineation_flag": row.get("human_delineation"),
                "legacy_ai_delineation_flag": row.get("AI_delineation"),
                "mri_date": row.get("mri_date"),
                "patient_age": row.get("patient_age"),
                "psa": row.get("psa"),
                "psad": row.get("psad"),
                "prostate_volume": row.get("prostate_volume"),
                "t2w_path": normalized_t2w_path,
                "adc_path": normalized_adc_path,
                "hbv_path": normalized_hbv_path,
                "lesion_mask_path": mask_path,
                "whole_gland_path": normalized_whole_gland_path,
                "zonal_path": normalize_relative_path(row.get("zonal_path"), cohort_id),
            }
        )

    manifest = pd.DataFrame.from_records(records)
    manifest["aggressive_csPCa"] = manifest["aggressive_csPCa"].astype("Int64")
    manifest["high_grade_csPCa"] = manifest["high_grade_csPCa"].astype("Int64")
    return manifest.sort_values(["cohort_id", "patient_id", "study_id"]).reset_index(drop=True)


def assign_splits(manifest: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = manifest.copy()
    result["split_role"] = "not_applicable"
    result["cv_fold"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result.loc[result["protocol_role"].eq("external_technical"), "split_role"] = (
        "external_technical"
    )

    primary_mask = result["protocol_role"].eq("primary") & result["metadata_eligible"]
    primary = result.loc[primary_mask].copy()
    if primary.empty:
        raise ValueError("No metadata-eligible primary cases were found")
    if primary["aggressive_csPCa"].isna().any():
        raise ValueError("Primary cases contain missing endpoint labels")

    target_per_patient = primary.groupby("patient_key")["aggressive_csPCa"].nunique()
    if (target_per_patient > 1).any():
        bad = target_per_patient[target_per_patient > 1].index.tolist()
        raise ValueError(f"Inconsistent endpoint within patient: {bad[:5]}")

    patient_table = (
        primary.groupby("patient_key", as_index=False)
        .agg(aggressive_csPCa=("aggressive_csPCa", "max"))
        .sort_values("patient_key")
        .reset_index(drop=True)
    )
    seed = int(config["splitting"]["seed"])
    test_fraction = float(config["splitting"]["locked_test_fraction"])
    development_patients, test_patients = train_test_split(
        patient_table,
        test_size=test_fraction,
        random_state=seed,
        shuffle=True,
        stratify=patient_table["aggressive_csPCa"],
    )
    development_keys = set(development_patients["patient_key"])
    test_keys = set(test_patients["patient_key"])

    result.loc[primary_mask & result["patient_key"].isin(development_keys), "split_role"] = (
        "development"
    )
    result.loc[primary_mask & result["patient_key"].isin(test_keys), "split_role"] = (
        "locked_test"
    )

    development = result.loc[result["split_role"].eq("development")].copy()
    folds = int(config["splitting"]["development_validation"]["folds"])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    dummy = np.zeros((len(development), 1), dtype=np.uint8)
    y = development["aggressive_csPCa"].astype(int).to_numpy()
    groups = development["patient_key"].to_numpy()
    for fold_index, (_, validation_positions) in enumerate(
        splitter.split(dummy, y, groups=groups)
    ):
        validation_indices = development.index[validation_positions]
        result.loc[validation_indices, "cv_fold"] = fold_index

    return result


def validate_manifest(manifest: pd.DataFrame, config: dict[str, Any]) -> None:
    if manifest["case_id"].duplicated().any():
        duplicates = manifest.loc[manifest["case_id"].duplicated(False), "case_id"].tolist()
        raise ValueError(f"Duplicate case_id values: {duplicates[:5]}")

    expected_primary = int(
        config["cohorts"]["primary_development"]["expected_cases_from_current_manifest"]
    )
    actual_primary = int((manifest["protocol_role"] == "primary").sum())
    if actual_primary != expected_primary:
        raise ValueError(f"Expected {expected_primary} primary cases, found {actual_primary}")

    for split_name in ("development", "locked_test"):
        split = manifest.loc[manifest["split_role"].eq(split_name)]
        if split.empty:
            raise ValueError(f"Split {split_name} is empty")

    development_patients = set(
        manifest.loc[manifest["split_role"].eq("development"), "patient_key"]
    )
    test_patients = set(
        manifest.loc[manifest["split_role"].eq("locked_test"), "patient_key"]
    )
    overlap = development_patients & test_patients
    if overlap:
        raise ValueError(f"Patient leakage between development and test: {sorted(overlap)[:5]}")

    dev = manifest.loc[manifest["split_role"].eq("development")]
    if dev["cv_fold"].isna().any():
        raise ValueError("Development cases without a CV fold")
    expected_folds = set(range(int(config["splitting"]["development_validation"]["folds"])))
    actual_folds = set(dev["cv_fold"].astype(int).unique())
    if actual_folds != expected_folds:
        raise ValueError(f"Expected folds {expected_folds}, found {actual_folds}")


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


def count_table(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    table = frame.groupby(columns, dropna=False).size().reset_index(name="count")
    return json.loads(table.to_json(orient="records"))


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    protocol_id = config["protocol"]["id"]
    output_dir = args.output_dir or PROJECT_ROOT / "artifacts" / "habitats" / protocol_id
    output_dir.mkdir(parents=True, exist_ok=True)

    case_manifest_path = output_dir / "case_manifest.csv"
    split_path = output_dir / "splits.json"
    protected = [case_manifest_path, split_path]
    if not args.overwrite and any(path.exists() for path in protected):
        existing = [str(path) for path in protected if path.exists()]
        raise FileExistsError(
            "Refusing to replace frozen artifacts. Pass --overwrite only before "
            f"formal test access. Existing: {existing}"
        )

    raw = pd.read_csv(args.input_csv)
    manifest = normalize_cases(raw)
    manifest = assign_splits(manifest, config)
    validate_manifest(manifest, config)

    exclusions = manifest.loc[
        manifest["metadata_exclusion_reasons"].ne(""),
        ["case_id", "protocol_role", "metadata_exclusion_reasons"],
    ].copy()
    exclusions.insert(1, "phase", "metadata")

    atomic_csv(manifest, case_manifest_path)
    atomic_csv(exclusions, output_dir / "metadata_exclusions.csv")

    primary = manifest.loc[manifest["protocol_role"].eq("primary")]
    assignments = []
    for patient_key, group in primary.groupby("patient_key", sort=True):
        assignments.append(
            {
                "patient_key": patient_key,
                "case_ids": sorted(group["case_id"].tolist()),
                "split_role": str(group["split_role"].iloc[0]),
                "cv_fold": (
                    int(group["cv_fold"].dropna().iloc[0])
                    if group["cv_fold"].notna().any()
                    else None
                ),
            }
        )

    split_payload = {
        "protocol_id": protocol_id,
        "protocol_version": config["protocol"]["version"],
        "seed": int(config["splitting"]["seed"]),
        "grouping_key": "patient_key",
        "stratification_key": config["splitting"]["stratification_key"],
        "assignments": assignments,
    }
    atomic_json(split_payload, split_path)

    summary = {
        "protocol_id": protocol_id,
        "protocol_version": config["protocol"]["version"],
        "input_csv": str(args.input_csv.resolve()),
        "input_csv_sha256": sha256_file(args.input_csv),
        "protocol_sha256": sha256_file(args.protocol),
        "case_manifest_sha256": sha256_file(case_manifest_path),
        "split_manifest_sha256": sha256_file(split_path),
        "total_rows": int(len(manifest)),
        "unique_patients": int(manifest["patient_key"].nunique()),
        "counts_by_protocol_role": count_table(manifest, ["protocol_role"]),
        "primary_counts_by_annotation_variant": count_table(
            primary, ["annotation_variant"]
        ),
        "primary_counts_by_split_and_outcome": count_table(
            primary, ["split_role", "aggressive_csPCa"]
        ),
        "development_counts_by_fold_and_outcome": count_table(
            primary.loc[primary["split_role"].eq("development")],
            ["cv_fold", "aggressive_csPCa"],
        ),
        "metadata_exclusion_count": int(len(exclusions)),
        "locked_test_policy": "Do not use outcomes until all development gates are frozen.",
    }
    atomic_json(summary, output_dir / "manifest_summary.json")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
