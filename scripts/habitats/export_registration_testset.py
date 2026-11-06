#!/usr/bin/env python3
"""Export a subsample of misregistered cases for registration experiments.

Pool: development and Prostate158 cases whose ADC/HBV alignment was rejected at
visual review. Cases with low lesion-DWI correspondence and larger estimated
offsets come first. Within each annotation set, cases are dealt to two testers
in snake order so both receive comparable difficulty. A few well-aligned
controls per tester check that a method does not damage good cases.

Each case folder holds the native images and masks (as distributed) and the
current common-grid outputs (physical identity, 1x1x3 mm T2W grid). The
reference lesion mask for scoring is the T2W-drawn contour: the PI-CAI mask, and
for Prostate158 the reader-1 T2W contour (its main mask is drawn on ADC). No
outcomes (ISUP, csPCa) are exported.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

BASE = Path("artifacts/habitats/prostate_mri_habitats_v1")
DATA_ROOT = Path("/projects/ceib/data_picai")
COMMON_FILES = ["t2w_common.nii.gz", "adc_common.nii.gz", "hbv_common.nii.gz",
                "lesion_mask_common.nii.gz", "whole_gland_mask_common.nii.gz",
                "zonal_mask_common.nii.gz", "multimodal_valid_mask.nii.gz"]
TESTERS = ("A", "B")


def load_pool() -> pd.DataFrame:
    flags = pd.read_csv(BASE / "lesion_dwi_offset/lesion_dwi_correspondence_flags.csv")
    offsets = pd.read_csv(BASE / "lesion_dwi_offset/lesion_dwi_offsets.csv")
    review = pd.read_csv(BASE / "registration_review_exclusions.csv")
    manifest = pd.read_csv(BASE / "case_manifest.csv")
    table = flags.merge(offsets[["case_id", "lesion_voxels", "adc_contrast_at_zero",
                                 "hbv_contrast_at_zero", "joint_offset_mm",
                                 "misalignment_class"]], on="case_id")
    table = table.merge(review[["case_id", "adc_decision", "hbv_decision"]], on="case_id", how="left")
    paths = ["t2w_path", "adc_path", "hbv_path", "lesion_mask_path", "whole_gland_path", "zonal_path"]
    return table.merge(manifest[["case_id"] + paths], on="case_id")


def select(table: pd.DataFrame, n_cases: int, n_controls: int, seed: int) -> pd.DataFrame:
    pool = table[table.visual_excluded].copy()
    pool = pool.sort_values(["low_correspondence", "joint_offset_mm"], ascending=False)
    shares = pool.annotation_variant.value_counts(normalize=True)
    quota = (shares * n_cases).round().astype(int)
    quota[quota.idxmax()] += n_cases - quota.sum()
    picked = []
    for variant, n in quota.items():
        chosen = pool[pool.annotation_variant == variant].head(n).copy()
        chosen["tester"] = [TESTERS[(0, 1, 1, 0)[i % 4]] for i in range(len(chosen))]  # A B B A ...
        chosen["role"] = "misregistered"
        picked.append(chosen)
    rng = np.random.default_rng(seed)
    clean = table[~table.visual_excluded & ~table.low_correspondence
                  & (table.misalignment_class == "aligned_or_minor")]
    variants = sorted(clean.annotation_variant.unique())
    for i in range(n_controls * len(TESTERS)):
        variant = variants[i % len(variants)]
        options = clean[(clean.annotation_variant == variant)
                        & ~clean.case_id.isin(pd.concat(picked).case_id)]
        row = options.iloc[[int(rng.integers(len(options)))]].copy()
        row["tester"] = TESTERS[i % len(TESTERS)]
        row["role"] = "control_well_aligned"
        picked.append(row)
    return pd.concat(picked).sort_values(["tester", "role", "case_id"])


def copy_case(row: pd.Series, out: Path) -> None:
    folder = out / f"tester_{row.tester}" / row.case_id
    native, common = folder / "native", folder / "current_common_grid"
    native.mkdir(parents=True, exist_ok=True)
    common.mkdir(parents=True, exist_ok=True)
    is_p158 = row.cohort_id == "prostate158"
    lesion_name = "lesion_mask_adc_reader1" if is_p158 else "lesion_mask"
    for key, name in [("t2w_path", "t2w"), ("adc_path", "adc"), ("hbv_path", "hbv"),
                      ("lesion_mask_path", lesion_name), ("whole_gland_path", "whole_gland_mask"),
                      ("zonal_path", "zonal_mask")]:
        if isinstance(row[key], str):
            source = DATA_ROOT / row[key]
            suffix = "".join(source.suffixes)
            shutil.copy2(source, native / f"{name}{suffix}")
    for name in COMMON_FILES:
        source = BASE / "phase3_registration/cases" / row.case_id / name
        if source.exists():  # Prostate158 has no zonal mask
            shutil.copy2(source, common / name)
    reference = common / "lesion_mask_t2w_reference.nii.gz"
    if is_p158:
        t2_contour = DATA_ROOT / Path(row.lesion_mask_path).parent / "t2_tumor_reader1.nii.gz"
        shutil.copy2(t2_contour, native / "lesion_mask_t2_reader1.nii.gz")
        grid = sitk.ReadImage(str(common / "t2w_common.nii.gz"))
        mask = sitk.Resample(sitk.ReadImage(str(t2_contour)) > 0, grid, sitk.Transform(),
                             sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        sitk.WriteImage(mask, str(reference), True)
    else:
        shutil.copy2(common / "lesion_mask_common.nii.gz", reference)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/registration_testset/registration_testset")
    parser.add_argument("--n-cases", type=int, default=40)
    parser.add_argument("--n-controls", type=int, default=3, help="controls per tester")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        shutil.rmtree(out)
    selection = select(load_pool(), args.n_cases, args.n_controls, args.seed)
    for _, row in selection.iterrows():
        copy_case(row, out)
    columns = ["tester", "role", "case_id", "cohort_id", "annotation_variant", "adc_decision",
               "hbv_decision", "low_correspondence", "misalignment_class", "joint_offset_mm",
               "adc_contrast_at_zero", "hbv_contrast_at_zero", "joint_contrast_at_zero",
               "lesion_voxels"]
    selection[columns].round(3).to_csv(out / "cases_manifest.csv", index=False)
    print(selection.groupby(["tester", "role", "annotation_variant"]).size().to_string())


if __name__ == "__main__":
    main()
