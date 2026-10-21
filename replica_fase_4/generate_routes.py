"""
Build a Phase 3 case manifest for the Phase 4 replication.

The project root is assumed to be:

    Tumor-habitats-prostate-cancer/

and this script is located at:

    Tumor-habitats-prostate-cancer/replica_fase_4/build_phase3_manifest.py

The generated CSV stores paths RELATIVE to the project root.

This script does not modify any medical image.
It only discovers and validates the expected Phase 3 outputs.
"""

from pathlib import Path
import csv
import sys


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

# .../Tumor-habitats-prostate-cancer/replica_fase_4/build_phase3_manifest.py
SCRIPT_DIR = Path(__file__).resolve().parent

# .../Tumor-habitats-prostate-cancer/
PROJECT_ROOT = SCRIPT_DIR.parent

# Phase 3 registered cases
CASES_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "habitats"
    / "prostate_mri_habitats_v1"
    / "phase3_registration"
    / "cases"
)

# Output manifest
OUTPUT_CSV = SCRIPT_DIR / "phase3_case_manifest.csv"


# ---------------------------------------------------------------------
# Expected Phase 3 files
# ---------------------------------------------------------------------

REQUIRED_FILES = {
    "t2w_path": "t2w_common.nii.gz",
    "adc_path": "adc_common.nii.gz",
    "hbv_path": "hbv_common.nii.gz",
    "lesion_path": "lesion_mask_common.nii.gz",
    "gland_path": "whole_gland_mask_common.nii.gz",
    "valid_path": "multimodal_valid_mask.nii.gz",
}


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def relative_to_project(path: Path) -> str:
    """
    Convert an absolute path to a path relative to PROJECT_ROOT.

    The CSV always uses '/' as separator.
    """
    return path.relative_to(PROJECT_ROOT).as_posix()


def discover_patient_directories() -> list[Path]:
    """Return patient/case directories under the Phase 3 cases directory."""

    if not CASES_DIR.exists():
        raise FileNotFoundError(
            f"Phase 3 cases directory does not exist:\n{CASES_DIR}"
        )

    if not CASES_DIR.is_dir():
        raise NotADirectoryError(
            f"Phase 3 cases path is not a directory:\n{CASES_DIR}"
        )

    return sorted(
        path for path in CASES_DIR.iterdir()
        if path.is_dir()
    )


def build_case_record(patient_dir: Path) -> tuple[dict, list[str]]:
    """
    Build one CSV record.

    Returns
    -------
    record:
        Dictionary containing case_id and all expected paths.

    missing:
        List of required files that do not exist.
    """

    case_id = patient_dir.name

    record = {
        "case_id": case_id,
    }

    missing = []

    for column, filename in REQUIRED_FILES.items():
        file_path = patient_dir / filename

        if file_path.is_file():
            record[column] = relative_to_project(file_path)
        else:
            record[column] = ""
            missing.append(filename)

    return record, missing


def write_manifest(records: list[dict]) -> None:
    """Write the manifest CSV."""

    fieldnames = [
        "case_id",
        "t2w_path",
        "adc_path",
        "hbv_path",
        "lesion_path",
        "gland_path",
        "valid_path",
    ]

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> int:

    print("=" * 70)
    print("Phase 3 → Phase 4 replication manifest")
    print("=" * 70)

    print(f"Project root:")
    print(f"  {PROJECT_ROOT}")

    print(f"\nPhase 3 cases:")
    print(f"  {CASES_DIR}")

    print(f"\nOutput CSV:")
    print(f"  {OUTPUT_CSV}")

    # -------------------------------------------------------------
    # Discover cases
    # -------------------------------------------------------------

    try:
        patient_dirs = discover_patient_directories()
    except (FileNotFoundError, NotADirectoryError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        return 1

    print(f"\nCases found: {len(patient_dirs)}")

    if not patient_dirs:
        print(
            "\nERROR: No patient/case directories were found.",
            file=sys.stderr,
        )
        return 1

    # -------------------------------------------------------------
    # Inspect every case
    # -------------------------------------------------------------

    records = []
    incomplete_cases = []

    for patient_dir in patient_dirs:

        record, missing = build_case_record(patient_dir)

        records.append(record)

        if missing:
            incomplete_cases.append(
                {
                    "case_id": patient_dir.name,
                    "missing": missing,
                }
            )

    # -------------------------------------------------------------
    # Report validation
    # -------------------------------------------------------------

    complete_count = len(records) - len(incomplete_cases)

    print(f"Complete cases: {complete_count}")
    print(f"Incomplete cases: {len(incomplete_cases)}")

    if incomplete_cases:
        print("\nIncomplete cases:")
        print("-" * 70)

        for item in incomplete_cases:
            print(f"\nCase: {item['case_id']}")

            for filename in item["missing"]:
                print(f"  MISSING: {filename}")

        print("\nERROR: Manifest was not generated because some cases are incomplete.")
        print("Fix the missing Phase 3 outputs before continuing.")

        return 1

    # -------------------------------------------------------------
    # Write CSV
    # -------------------------------------------------------------

    write_manifest(records)

    print("\nManifest successfully generated:")
    print(f"  {OUTPUT_CSV}")

    print("\nValidation summary:")
    print(f"  Total cases : {len(records)}")
    print(f"  Complete    : {complete_count}")
    print(f"  Incomplete  : 0")

    print("\nPath convention:")
    print("  All paths are relative to the project root.")

    print("\nExample:")
    if records:
        print(f"  case_id   = {records[0]['case_id']}")
        print(f"  t2w_path  = {records[0]['t2w_path']}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
