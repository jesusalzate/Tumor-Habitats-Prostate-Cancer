#!/usr/bin/env python3
"""Score lesion-to-diffusion alignment before and after a registration method.

For every case folder in --root, the T2W-drawn lesion mask
(current_common_grid/lesion_mask_t2w_reference.nii.gz) is
compared with ADC and HBV: ADC should be lower inside the lesion than in a
3-voxel ring around it, HBV higher. Contrast is the ring-minus-lesion median
difference in units of the gland's robust spread (ADC and HBV signs aligned so
that higher is better). The joint score is ADC + HBV.

Baseline: current_common_grid/{adc,hbv}_common.nii.gz.
Candidate: <case>/results/<method>/{adc,hbv}_registered.nii.gz, which must be
on the same grid as current_common_grid/t2w_common.nii.gz.

Usage:
    python evaluate_alignment.py --root tester_A --method my_method
Requires: numpy, pandas, scipy, SimpleITK.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage


def load(path: Path, reference: sitk.Image | None = None) -> np.ndarray:
    image = sitk.ReadImage(str(path))
    if reference is not None:
        same = (image.GetSize() == reference.GetSize()
                and np.allclose(image.GetSpacing(), reference.GetSpacing(), atol=1e-3)
                and np.allclose(image.GetOrigin(), reference.GetOrigin(), atol=1e-2)
                and np.allclose(image.GetDirection(), reference.GetDirection(), atol=1e-4))
        if not same:
            raise ValueError(f"{path} is not on the t2w_common grid; resample it first")
    return sitk.GetArrayFromImage(image).astype(np.float32)


def robust_scale(values: np.ndarray) -> float:
    scale = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if scale <= 0:
        scale = float(np.subtract(*np.percentile(values, [75, 25]))) / 1.349
    return max(scale, 1e-6)


def ring(mask: np.ndarray, valid: np.ndarray, voxels: int = 3) -> np.ndarray:
    structure = np.zeros((1, 3, 3), dtype=bool)
    structure[0] = ndimage.generate_binary_structure(2, 1)
    return ndimage.binary_dilation(mask, structure, iterations=voxels) & ~mask & valid


def contrast(image: np.ndarray, lesion: np.ndarray, around: np.ndarray, gland: np.ndarray,
             sign: float) -> float:
    inside, outside = image[lesion & np.isfinite(image)], image[around & np.isfinite(image)]
    if inside.size < 10 or outside.size < 10:
        return np.nan
    return float(sign * (np.median(outside) - np.median(inside)) / robust_scale(image[gland]))


def score(case: Path, adc_path: Path, hbv_path: Path) -> dict:
    common = case / "current_common_grid"
    reference = sitk.ReadImage(str(common / "t2w_common.nii.gz"))
    lesion = load(common / "lesion_mask_t2w_reference.nii.gz", reference) > 0
    gland = load(common / "whole_gland_mask_common.nii.gz", reference) > 0
    adc, hbv = load(adc_path, reference), load(hbv_path, reference)
    valid = np.isfinite(adc) & np.isfinite(hbv) & (adc != 0) & (hbv != 0)
    around = ring(lesion, valid)
    out = {"adc": contrast(adc, lesion & valid, around, gland & valid, 1.0),
           "hbv": contrast(hbv, lesion & valid, around, gland & valid, -1.0)}
    out["joint"] = out["adc"] + out["hbv"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="tester_A or tester_B")
    parser.add_argument("--method", required=True, help="name of the folder under <case>/results/")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    rows = []
    for case in sorted(p for p in Path(args.root).iterdir() if p.is_dir()):
        common = case / "current_common_grid"
        row = {"case_id": case.name}
        base = score(case, common / "adc_common.nii.gz", common / "hbv_common.nii.gz")
        row |= {f"baseline_{k}": v for k, v in base.items()}
        method_dir = case / "results" / args.method
        if (method_dir / "adc_registered.nii.gz").exists():
            new = score(case, method_dir / "adc_registered.nii.gz", method_dir / "hbv_registered.nii.gz")
            row |= {f"method_{k}": v for k, v in new.items()}
            row["delta_joint"] = new["joint"] - base["joint"]
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    output = args.output or f"alignment_scores_{Path(args.root).name}_{args.method}.csv"
    table.to_csv(output, index=False)
    print(table.to_string(index=False))
    if "delta_joint" in table:
        done = table.dropna(subset=["delta_joint"])
        print(f"\nCases scored: {len(done)}; median delta joint: {done.delta_joint.median():.2f}; "
              f"improved: {(done.delta_joint > 0.25).sum()}; worsened: {(done.delta_joint < -0.25).sum()}")


if __name__ == "__main__":
    main()
