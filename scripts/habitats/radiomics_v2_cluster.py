#!/usr/bin/env python3
"""Phase 3 of PLAN_RADIOMICA_HABITATS.md: block-weighted habitat clustering.

Combines the Panel A intensities with a radiomic variant (features.h5 following
the common interface, or the original Panel B maps as a baseline) and compares
flat k-means, Gaussian mixtures and a hierarchical split of the frozen Panel A
habitats against the technical criteria fixed in the plan. Development cases
with clean registration are used for fitting; Prostate158 only for transfer.
No outcome data are read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture

try:
    from .reconstruct_phase7_habitat_maps import assign_habitats, load_models
except ImportError:
    from reconstruct_phase7_habitat_maps import assign_habitats, load_models

PROJECT_ROOT = Path(__file__).resolve().parents[2]
V1 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1"
V3 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1_3"
PHASE5 = V1 / "phase5_feature_panels/feature_panels.h5"
EXCLUSIONS = V1 / "registration_review_exclusions.csv"
SEED = 42


# ---------------------------------------------------------------- data
def load_variant(variant: str, root: Path) -> tuple[dict, list[str]]:
    """Per-lesion radiomic matrices keyed by (case_id, lesion_id), rows in index_zyx order."""
    data = {}
    if variant == "panel_b":
        with h5py.File(PHASE5, "r") as f:
            names = json.loads(f.attrs["panel_b_feature_names_json"])[3:]
            for case_id, case in f["cases"].items():
                for lesion_id, lesion in case["lesions"].items():
                    if "panel_b_features" in lesion:
                        data[case_id, lesion_id] = np.asarray(lesion["panel_b_features"], np.float64)[:, 3:]
        return data, names
    with h5py.File(root / "features.h5", "r") as f:
        names = json.loads(f.attrs["feature_names_json"])
        for case_id, case in f["cases"].items():
            for lesion_id, lesion in case["lesions"].items():
                data[case_id, lesion_id] = np.asarray(lesion["features"], np.float64)
    return data, names


def load_panel_a() -> tuple[dict, dict]:
    intensities, meta = {}, {}
    with h5py.File(PHASE5, "r") as f:
        for case_id, case in f["cases"].items():
            for lesion_id, lesion in case["lesions"].items():
                if "panel_a_features" in lesion:
                    intensities[case_id, lesion_id] = np.asarray(lesion["panel_a_features"], np.float64)
                    meta[case_id, lesion_id] = (str(case.attrs["split_role"]), str(case.attrs["patient_key"]))
    return intensities, meta


def sample(keys, intensities, radiomics, cap, rng):
    rows_a, rows_r, groups, lesion_ids = [], [], [], []
    for key in keys:
        n = len(intensities[key])
        idx = rng.choice(n, min(n, cap), replace=False)
        rows_a.append(intensities[key][idx])
        rows_r.append(radiomics[key][idx])
        groups.extend([key[0]] * len(idx))
        lesion_ids.extend([f"{key[0]}/{key[1]}"] * len(idx))
    return np.vstack(rows_a), np.vstack(rows_r), np.asarray(groups), np.asarray(lesion_ids)


# ---------------------------------------------------------------- block weighting
class BlockEmbedding:
    """Robust-scale and winsorize each block, PCA it, and give every block the same total variance."""

    def __init__(self, variance: float = 0.9, max_components: int = 6):
        self.variance, self.max_components = variance, max_components

    def fit(self, blocks: list[np.ndarray]):
        self.params = []
        for block in blocks:
            med = np.nanmedian(block, axis=0)
            iqr = np.subtract(*np.nanpercentile(block, [75, 25], axis=0))
            iqr = np.where(iqr > 0, iqr, 1.0)
            z = np.nan_to_num((block - med) / iqr)
            low, high = np.percentile(z, [1, 99], axis=0)  # extreme texture values would form tiny clusters
            z = np.clip(z, low, high)
            pca = PCA(n_components=min(self.max_components, block.shape[1]), random_state=SEED).fit(z)
            keep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), self.variance) + 1)
            keep = min(keep, pca.n_components_)
            total = pca.explained_variance_[:keep].sum()
            self.params.append((med, iqr, pca, keep, np.sqrt(total), low, high))
        return self

    def transform(self, blocks: list[np.ndarray]) -> np.ndarray:
        parts = []
        for block, (med, iqr, pca, keep, norm, low, high) in zip(blocks, self.params):
            z = np.clip(np.nan_to_num((block - med) / iqr), low, high)
            parts.append(pca.transform(z)[:, :keep] / norm)
        return np.hstack(parts)


# ---------------------------------------------------------------- metrics
def order_by_adc(labels: np.ndarray, adc: np.ndarray, k: int) -> np.ndarray:
    means = np.array([adc[labels == c].mean() if (labels == c).any() else np.inf for c in range(k)])
    rank = np.empty(k, int)
    rank[np.argsort(means)] = np.arange(k)
    return rank[labels]


def describe(labels, lesion_ids, k) -> dict:
    prevalence = np.bincount(labels, minlength=k) / len(labels)
    frame = pd.DataFrame({"lesion": lesion_ids, "label": labels})
    presence = [frame.groupby("lesion").label.apply(lambda s, c=c: (s == c).any()).mean() for c in range(k)]
    return {"max_prevalence": float(prevalence.max()), "min_prevalence": float(prevalence.min()),
            "min_lesion_presence": float(min(presence))}


def fit_model(kind, x, k, seed):
    if kind == "kmeans":
        model = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(x)
    else:
        model = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=seed).fit(x)
    return model


def bootstrap_ari(kind, x, groups, reference, k, reps, rng):
    patients = np.unique(groups)
    members = {p: np.flatnonzero(groups == p) for p in patients}
    scores = []
    for r in range(reps):
        idx = np.concatenate([members[p] for p in rng.choice(patients, len(patients), replace=True)])
        model = fit_model(kind, x[idx], k, SEED + r + 1)
        scores.append(adjusted_rand_score(reference, model.predict(x)))
    return float(np.median(scores))


# ---------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="panel_b, or a folder name under artifacts/habitats/radiomics_v2")
    parser.add_argument("--only-passing", action="store_true", help="use only features with passes_filters in feature_stability.csv")
    parser.add_argument("--cap", type=int, default=400, help="voxels sampled per lesion")
    parser.add_argument("--bootstrap", type=int, default=30)
    parser.add_argument("--k", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    args = parser.parse_args()
    root = PROJECT_ROOT / "artifacts/habitats/radiomics_v2" / args.variant
    out = root / "clustering" if args.variant != "panel_b" else PROJECT_ROOT / "artifacts/habitats/radiomics_v2/panel_b_baseline"
    out.mkdir(parents=True, exist_ok=True)

    radiomics, names = load_variant(args.variant, root)
    if args.only_passing and args.variant != "panel_b":
        stab = pd.read_csv(root / "feature_stability.csv")
        keep = [names.index(f) for f in stab.loc[stab.passes_filters.astype(bool), "feature"]]
        if len(keep) < 3:
            raise SystemExit(f"Only {len(keep)} features pass the filters: variant fails the phase 2 gate")
        radiomics = {key: m[:, keep] for key, m in radiomics.items()}
        names = [names[i] for i in keep]
    intensities, meta = load_panel_a()
    excluded = set(pd.read_csv(EXCLUSIONS).case_id)
    dev = sorted(k for k in radiomics if k in meta and meta[k][0] == "development" and k[0] not in excluded)
    ext = sorted(k for k in radiomics if k in meta and meta[k][0] == "external_technical")
    rng = np.random.default_rng(SEED)
    xa, xr, groups, lesion_ids = sample(dev, intensities, radiomics, args.cap, rng)
    ea, er, _, ext_ids = sample(ext, intensities, radiomics, args.cap, rng)

    embed = BlockEmbedding().fit([xa, xr])
    x, xe = embed.transform([xa, xr]), embed.transform([ea, er])
    panel_a = load_models(V3 / "phase6_habitat_discovery/habitat_models.h5")["panel_a"]
    a_labels = assign_habitats(xa, panel_a)[0] - 1
    adc = xa[:, 1]

    rows = []
    for kind in ("kmeans", "gmm"):
        for k in args.k:
            seeds = [fit_model(kind, x, k, s).predict(x) for s in (11, 23, 42, 71, 101)]
            reference = seeds[2]
            seed_ari = float(np.median([adjusted_rand_score(reference, s) for i, s in enumerate(seeds) if i != 2]))
            boot = bootstrap_ari(kind, x, groups, reference, k, args.bootstrap, np.random.default_rng(SEED))
            labels = order_by_adc(reference, adc, k)
            ext_labels = fit_model(kind, x, k, 42).predict(xe)
            rows.append({"architecture": kind, "k": k, "bootstrap_ari": boot, "seed_ari": seed_ari,
                         **describe(labels, lesion_ids, k),
                         "nmi_vs_panel_a": float(normalized_mutual_info_score(a_labels, labels)),
                         "external_habitats_present": int(len(np.unique(ext_labels)) == k)})
            print(rows[-1], flush=True)

    # Hierarchical: split each frozen Panel A habitat in two using the radiomic block only.
    xr_only = embed.transform([xa, xr])[:, embed.params[0][3]:]
    sub = np.zeros(len(xa), int)
    split_rows = []
    for h in range(3):
        mask = a_labels == h
        model = KMeans(n_clusters=2, n_init=20, random_state=SEED).fit(xr_only[mask])
        seeds = [KMeans(n_clusters=2, n_init=20, random_state=s).fit(xr_only[mask]).predict(xr_only[mask])
                 for s in (11, 23, 71, 101)]
        ref = model.predict(xr_only[mask])
        sub[mask] = h * 2 + ref
        split_rows.append({"panel_a_habitat": f"H{h + 1}", "voxels": int(mask.sum()),
                           "split_share": float(ref.mean()),
                           "seed_ari": float(np.median([adjusted_rand_score(ref, s) for s in seeds]))})
    hierarchical = {"architecture": "hierarchical_panel_a_x2", "k": 6, **describe(sub, lesion_ids, 6),
                    "nmi_vs_panel_a": float(normalized_mutual_info_score(a_labels, sub)),
                    "split_seed_ari_min": float(min(r["seed_ari"] for r in split_rows))}
    rows.append(hierarchical)

    table = pd.DataFrame(rows)
    table["passes_technical"] = (
        (table.bootstrap_ari.fillna(1) >= 0.80) & (table.seed_ari.fillna(table.get("split_seed_ari_min", 1)) >= 0.80)
        & (table.max_prevalence <= 0.70) & (table.min_prevalence >= 0.02)
        & (table.min_lesion_presence >= 0.20) & (table.nmi_vs_panel_a < 0.70)
        & (table.external_habitats_present.fillna(1) == 1))
    # The hierarchical model contains Panel A by design: judge its splits instead of NMI.
    hier = table.architecture == "hierarchical_panel_a_x2"
    shares = [r["split_share"] for r in split_rows]
    table.loc[hier, "passes_technical"] = bool(
        hierarchical["split_seed_ari_min"] >= 0.80 and all(0.10 <= v <= 0.90 for v in shares)
        and hierarchical["min_lesion_presence"] >= 0.20)
    table.to_csv(out / "clustering_comparison.csv", index=False)
    pd.DataFrame(split_rows).to_csv(out / "hierarchical_splits.csv", index=False)
    (out / "summary.json").write_text(json.dumps({
        "variant": args.variant, "features": names, "development_lesions": len(dev),
        "external_lesions": len(ext), "voxels_sampled": int(len(xa)),
        "block_components": [int(p[3]) for p in embed.params], "outcomes_used": False}, indent=2))
    print(table.round(3).to_string(index=False))
    print(pd.DataFrame(split_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
