#!/usr/bin/env python3
"""Estimate, per case, how far the lesion mask is from the lesion seen in ADC/HBV.

The mask (T2W grid) is shifted rigidly over a grid of in-plane and slice
offsets. For each offset the lesion-versus-ring contrast is computed: ADC
should be lower inside than in the surrounding ring, HBV higher. The offset
that maximizes contrast estimates the mask-to-DWI misalignment. ADC and HBV
come from the same diffusion acquisition, so their offsets should agree;
agreement is used as an internal consistency check. No outcomes are read.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

try:
    from .build_phase5_feature_panels import resolve_project_path
except ImportError:
    from build_phase5_feature_panels import resolve_project_path


DEFAULT_CASES = "artifacts/habitats/prostate_mri_habitats_v1/phase3_registration/cases"
DEFAULT_OUTPUT = "artifacts/habitats/prostate_mri_habitats_v1/lesion_dwi_offset"


def read(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def ring_mask(mask: np.ndarray, valid: np.ndarray, ring_voxels: int) -> np.ndarray:
    structure = np.zeros((1, 3, 3), dtype=bool)
    structure[0] = ndimage.generate_binary_structure(2, 1)
    dilated = ndimage.binary_dilation(mask, structure, iterations=ring_voxels)
    return dilated & ~mask & valid


def contrast(image: np.ndarray, inside: np.ndarray, ring: np.ndarray, sign: float,
             scale: float) -> float:
    """Ring-minus-lesion median difference in units of the gland's robust spread."""
    a, b = image[inside], image[ring]
    if a.size < 10 or b.size < 10:
        return np.nan
    return float(sign * (np.median(b) - np.median(a)) / scale)


def robust_scale(values: np.ndarray) -> float:
    scale = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    if scale <= 0:
        scale = float(np.subtract(*np.percentile(values, [75, 25]))) / 1.349
    return max(scale, 1e-6)


def shift_mask(mask: np.ndarray, dz: int, dy: int, dx: int) -> np.ndarray:
    return ndimage.shift(mask.astype(np.uint8), (dz, dy, dx), order=0, mode="constant", cval=0) > 0


def measure_case(case_id: str, cases_dir: str, max_inplane: int, max_slices: int,
                 ring_voxels: int, spacing: tuple[float, float, float]) -> dict:
    folder = Path(cases_dir) / case_id
    mask = read(folder / "lesion_mask_common.nii.gz") > 0
    valid = read(folder / "multimodal_valid_mask.nii.gz") > 0
    gland = (read(folder / "whole_gland_mask_common.nii.gz") > 0) & valid
    adc = read(folder / "adc_common.nii.gz").astype(np.float32)
    hbv = read(folder / "hbv_common.nii.gz").astype(np.float32)
    scales = {"adc": robust_scale(adc[gland]), "hbv": robust_scale(hbv[gland])}
    # Crop around the lesion so every shift stays inside the box.
    zz, yy, xx = np.nonzero(mask)
    pad = (max_slices + 1, max_inplane + ring_voxels + 2, max_inplane + ring_voxels + 2)
    box = tuple(
        slice(max(int(lo) - p, 0), min(int(hi) + p + 1, n))
        for lo, hi, p, n in zip((zz.min(), yy.min(), xx.min()), (zz.max(), yy.max(), xx.max()), pad, mask.shape)
    )
    mask, valid = mask[box], valid[box]
    images = {"adc": (adc[box], 1.0), "hbv": (hbv[box], -1.0)}
    row: dict = {"case_id": case_id, "lesion_voxels": int(mask.sum())}
    offsets = [(dz, dy, dx)
               for dz in range(-max_slices, max_slices + 1)
               for dy in range(-max_inplane, max_inplane + 1)
               for dx in range(-max_inplane, max_inplane + 1)]
    scores = {}
    for name, (image, sign) in images.items():
        scores[name] = np.full(len(offsets), np.nan)
        for i, (dz, dy, dx) in enumerate(offsets):
            moved = shift_mask(mask, dz, dy, dx) & valid
            if moved.sum() < 0.9 * mask.sum():
                continue
            scores[name][i] = contrast(
                image, moved, ring_mask(moved, valid, ring_voxels), sign, scales[name])
    scores["joint"] = scores["adc"] + scores["hbv"]
    zero_index = offsets.index((0, 0, 0))
    for name, values in scores.items():
        best = int(np.nanargmax(values))
        dz, dy, dx = offsets[best]
        row |= {
            f"{name}_contrast_at_zero": float(values[zero_index]),
            f"{name}_contrast_best": float(values[best]),
            f"{name}_contrast_gain": float(values[best] - values[zero_index]),
            f"{name}_dz_slices": dz, f"{name}_dy_vox": dy, f"{name}_dx_vox": dx,
            f"{name}_offset_mm": float(np.sqrt((dz * spacing[2]) ** 2 + (dy * spacing[1]) ** 2
                                               + (dx * spacing[0]) ** 2)),
            f"{name}_at_search_limit": bool(max(abs(dy), abs(dx)) == max_inplane),
        }
    row["adc_hbv_offset_disagreement_mm"] = float(np.sqrt(
        ((row["adc_dz_slices"] - row["hbv_dz_slices"]) * spacing[2]) ** 2
        + ((row["adc_dy_vox"] - row["hbv_dy_vox"]) * spacing[1]) ** 2
        + ((row["adc_dx_vox"] - row["hbv_dx_vox"]) * spacing[0]) ** 2))
    return row


def classify(table: pd.DataFrame, min_offset_mm: float, min_gain: float,
             min_visible_contrast: float) -> np.ndarray:
    """Joint ADC+HBV offset classes; thresholds fixed before looking at the cohort."""
    shifted = table["joint_offset_mm"] >= min_offset_mm
    improves = table["joint_contrast_gain"] >= min_gain
    not_visible = table["joint_contrast_best"] < min_visible_contrast
    return np.select(
        [not_visible,
         shifted & improves & ~table["joint_at_search_limit"],
         shifted & improves & table["joint_at_search_limit"]],
        ["dwi_lesion_not_visible", "relevant_offset", "relevant_offset_at_search_limit"],
        default="aligned_or_minor",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--max-inplane-voxels", type=int, default=6)
    parser.add_argument("--max-slices", type=int, default=1)
    parser.add_argument("--ring-voxels", type=int, default=3)
    parser.add_argument("--min-offset-mm", type=float, default=3.0)
    parser.add_argument("--min-gain", type=float, default=0.5)
    parser.add_argument("--min-visible-contrast", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases_dir = resolve_project_path(args.cases_dir)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    case_ids = args.case_id or sorted(p.name for p in cases_dir.iterdir() if p.is_dir())
    spacing = (1.0, 1.0, 3.0)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(
            measure_case, case_ids, [str(cases_dir)] * len(case_ids),
            [args.max_inplane_voxels] * len(case_ids), [args.max_slices] * len(case_ids),
            [args.ring_voxels] * len(case_ids), [spacing] * len(case_ids), chunksize=4))
    table = pd.DataFrame(rows)
    table["misalignment_class"] = classify(
        table, args.min_offset_mm, args.min_gain, args.min_visible_contrast)
    name = "lesion_dwi_offsets_selected.csv" if args.case_id else "lesion_dwi_offsets.csv"
    table.to_csv(output_dir / name, index=False)
    print(table["misalignment_class"].value_counts().to_string())
    print(f"Wrote {output_dir / name}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
