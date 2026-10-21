#!/usr/bin/env python3
"""Robustness of the habitat phenotype to who draws the contour and on which sequence.

Prostate158 provides tumour contours from two readers on ADC and from reader 1 on
T2W. The frozen Panel A habitat model (variant v1_3) assigns every voxel from its
signal alone, so contours only change which voxels form the lesion. For each
contour the lesion phenotype is computed and compared between contours.
No outcome data are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

try:
    from .reconstruct_phase7_habitat_maps import assign_habitats, load_models
except ImportError:
    from reconstruct_phase7_habitat_maps import assign_habitats, load_models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1"
V3 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1_3"
P158 = Path("/projects/ceib/data_picai/data/prostate158")
CONTOURS = {
    "adc_reader1": "adc_tumor_reader1.nii.gz",
    "adc_reader2": "adc_tumor_reader2.nii.gz",
    "t2_reader1": "t2_tumor_reader1.nii.gz",
}
COMPARISONS = [("adc_reader1", "adc_reader2", "Inter-reader (ADC contours)"),
               ("adc_reader1", "t2_reader1", "Contour sequence (ADC vs T2W, reader 1)")]
DESCRIPTORS = ["volume_ml", "h1_fraction", "h2_fraction", "h3_fraction", "h1_volume_ml", "entropy",
               "mean_uncertainty", "h1_border_distance_mm", "h1_components", "dwi_contrast"]


def resample_to(reference: sitk.Image, path: Path) -> np.ndarray:
    image = sitk.ReadImage(str(path))
    out = sitk.Resample(image, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, image.GetPixelID())
    return sitk.GetArrayFromImage(out) > 0


def phenotype(mask: np.ndarray, labels_volume: np.ndarray, uncertainty_volume: np.ndarray,
              adc: np.ndarray, hbv: np.ndarray, gland: np.ndarray, spacing_zyx: tuple) -> dict:
    voxel_ml = float(np.prod(spacing_zyx)) / 1000
    labels = labels_volume[mask]
    n = labels.size
    row = {"voxels": int(n), "volume_ml": n * voxel_ml}
    if n < 20:
        return row
    fractions = np.array([(labels == h).mean() for h in (1, 2, 3)])
    nz = fractions[fractions > 0]
    row |= {f"h{h}_fraction": float(f) for h, f in zip((1, 2, 3), fractions)}
    row["h1_volume_ml"] = float((labels == 1).sum() * voxel_ml)
    row["entropy"] = float(-(nz * np.log2(nz)).sum())
    row["mean_uncertainty"] = float(uncertainty_volume[mask].mean())
    border = ndimage.distance_transform_edt(mask, sampling=spacing_zyx)
    h1 = mask & (labels_volume == 1)
    row["h1_border_distance_mm"] = float(np.median(border[h1])) if h1.any() else np.nan
    row["h1_components"] = int(ndimage.label(h1, structure=np.ones((3, 3, 3)))[1]) if h1.any() else 0
    # Contour-diffusion contrast: ring of 3 in-plane voxels, in units of gland robust spread.
    ring = ndimage.binary_dilation(mask, structure=np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
                                                             [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                                                             [[0, 0, 0], [0, 1, 0], [0, 0, 0]]]),
                                   iterations=3) & ~mask
    def spread(x):
        return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-6
    if ring.sum() > 10 and gland.sum() > 100:
        row["dwi_contrast"] = float((np.median(adc[ring]) - np.median(adc[mask])) / spread(adc[gland])
                                    + (np.median(hbv[mask]) - np.median(hbv[ring])) / spread(hbv[gland]))
    return row


def icc_a1(x: np.ndarray, y: np.ndarray) -> float:
    """ICC(A,1): two-way random effects, absolute agreement, single rater."""
    data = np.column_stack([x, y])
    n, k = data.shape
    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=V3 / "contour_robustness")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    model = load_models(V3 / "phase6_habitat_discovery/habitat_models.h5")["panel_a"]
    require_order = ["t2w_intensity", "adc_intensity", "hbv_intensity"]
    assert model["selected_feature_names"] == require_order, model["selected_feature_names"]

    rows = []
    with h5py.File(V1 / "phase4_preprocessing/normalized_modalities.h5", "r") as norm:
        cases = sorted(c for c in norm["cases"] if c.startswith("prostate158"))
        for case_id in cases:
            group = norm["cases"][case_id]
            folder_id = case_id.split("__")[1].zfill(3)
            reference = sitk.ReadImage(str(V1 / "phase3_registration/cases" / case_id / "t2w_common.nii.gz"))
            spacing_zyx = tuple(reversed(reference.GetSpacing()))
            valid = np.asarray(group["multimodal_valid_mask"]) > 0
            gland = (np.asarray(group["whole_gland_mask"]) > 0) & valid
            t2w, adc, hbv = (np.asarray(group[m], dtype=np.float64) for m in ("t2w", "adc", "hbv"))
            labels_volume = np.zeros(valid.shape, np.uint8)
            uncertainty_volume = np.zeros(valid.shape, np.float32)
            idx = np.nonzero(valid)
            labels, uncertainty, _ = assign_habitats(np.column_stack([t2w[idx], adc[idx], hbv[idx]]), model)
            labels_volume[idx] = labels
            uncertainty_volume[idx] = uncertainty
            for name, file in CONTOURS.items():
                path = P158 / folder_id / file
                if not path.exists():
                    continue
                mask = resample_to(reference, path) & valid
                rows.append({"case_id": case_id, "contour": name}
                            | phenotype(mask, labels_volume, uncertainty_volume, adc, hbv, gland, spacing_zyx))
            masks = {n: resample_to(reference, P158 / folder_id / f) & valid
                     for n, f in CONTOURS.items() if (P158 / folder_id / f).exists()}
            for a, b, _ in COMPARISONS:
                if a in masks and b in masks and masks[a].any() and masks[b].any():
                    dice = 2 * (masks[a] & masks[b]).sum() / (masks[a].sum() + masks[b].sum())
                    rows.append({"case_id": case_id, "contour": f"dice:{a}:{b}", "dice": float(dice)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "contour_phenotypes.csv", index=False)

    summary = []
    for a, b, label in COMPARISONS:
        pa = table[table.contour == a].set_index("case_id")
        pb = table[table.contour == b].set_index("case_id")
        common = pa.index.intersection(pb.index)
        common = [c for c in common if pa.loc[c, "voxels"] >= 20 and pb.loc[c, "voxels"] >= 20]
        dice = table[table.contour == f"dice:{a}:{b}"].set_index("case_id").reindex(common)["dice"]
        for d in DESCRIPTORS:
            x, y = pa.loc[common, d].astype(float), pb.loc[common, d].astype(float)
            ok = x.notna() & y.notna()
            summary.append({"comparison": label, "descriptor": d, "n": int(ok.sum()),
                            "median_a": float(x[ok].median()), "median_b": float(y[ok].median()),
                            "median_difference_b_minus_a": float((y[ok] - x[ok]).median()),
                            "icc_a1": icc_a1(x[ok].values, y[ok].values),
                            "median_dice": float(dice.median())})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "contour_agreement.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"cases": len(cases), "outcomes_used": False}, indent=2))
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
