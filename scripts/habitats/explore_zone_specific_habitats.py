#!/usr/bin/env python3
"""Exploratory zone-specific habitats (peripheral vs transition zone).

Fits one three-habitat k-means model per zone on development index lesions
(registration-clean cases), without outcome data, orders habitats by ascending
ADC, and compares the association of the restricted-diffusion core fraction with
ISUP grade group against the shared (global) model, within each zone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1"
V3 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1_3"
SEED = 42
VOXELS_PER_LESION = 500


def rho_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    rho = spearmanr(x, y)[0]
    boot = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    return float(rho), *map(float, np.nanpercentile(boot, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=V3 / "zone_specific_habitats")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    main_table = pd.read_csv(V3 / "phase8c_core_zone_main/case_table.csv")
    legacy_ids = set(pd.read_csv(V3 / "phase8c_core_zone_legacy/case_table.csv").case_id)
    table = main_table[main_table.zone_pz.notna()].copy()

    voxels = {}
    with h5py.File(V1 / "phase5_feature_panels/feature_panels.h5", "r") as panels:
        for row in table.itertuples():
            voxels[row.case_id] = np.asarray(panels["cases"][row.case_id]["lesions"][row.lesion_id]["panel_a_features"],
                                             dtype=np.float64)  # columns: T2W, ADC, HBV (normalised)
    rng = np.random.default_rng(SEED)
    results, centroids = [], {}
    for zone, label in ((1.0, "peripheral"), (0.0, "transition")):
        zone_cases = table[table.zone_pz == zone].case_id.tolist()
        sample = np.vstack([v[rng.choice(len(v), min(len(v), VOXELS_PER_LESION), replace=False)]
                            for v in (voxels[c] for c in zone_cases)])
        center = np.median(sample, axis=0)
        scale = np.subtract(*np.percentile(sample, [75, 25], axis=0))
        model = KMeans(n_clusters=3, n_init=50, random_state=SEED).fit((sample - center) / scale)
        order = np.argsort(model.cluster_centers_[:, 1])  # ascending ADC -> H1, H2, H3
        rank = np.empty(3, int)
        rank[order] = np.arange(3)
        centroids[label] = (model.cluster_centers_[order] * scale + center).round(2).tolist()
        for case in zone_cases:
            labels = rank[model.predict((voxels[case] - center) / scale)]
            table.loc[table.case_id == case, "zone_h1_fraction"] = float((labels == 0).mean())
    for subset_name, subset in (("main", table), ("legacy", table[table.case_id.isin(legacy_ids)])):
        for zone, label in ((1.0, "peripheral"), (0.0, "transition")):
            part = subset[subset.zone_pz == zone]
            isup = part.case_ISUP.values
            for model_name, column in (("shared model", "ha_h1_fraction"), ("zone-specific model", "zone_h1_fraction")):
                x = part[column].values
                rho, lo, hi = rho_ci(x, isup, np.random.default_rng(SEED))
                auc4 = roc_auc_score(part.high_grade_cspca, x) if 0 < part.high_grade_cspca.sum() < len(part) else np.nan
                results.append({"cohort": subset_name, "zone": label, "model": model_name, "n": len(part),
                                "n_isup_ge4": int(part.high_grade_cspca.sum()), "rho_isup": rho, "rho_ci_low": lo,
                                "rho_ci_high": hi, "auc_isup_ge3": roc_auc_score(part.aggressive_cspca, x),
                                "auc_isup_ge4": auc4})
    results = pd.DataFrame(results)
    results.to_csv(out / "zone_specific_core_association.csv", index=False)
    table[["case_id", "zone_pz", "ha_h1_fraction", "zone_h1_fraction"]].to_csv(out / "zone_core_fractions.csv", index=False)
    (out / "centroids.json").write_text(json.dumps({"columns": ["T2W", "ADC", "HBV"], **centroids}, indent=2))
    print(json.dumps(centroids, indent=1))
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
