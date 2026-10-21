#!/usr/bin/env python3
"""Habitat-centred figures for the manuscript (figures 2-6, S1-S2).

Uses the scientific-visualization skill helpers (scoped style, Okabe-Ito colours,
constrained layout, explicit export). Reads existing outputs; fits no model.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKILL = PROJECT_ROOT / ".claude/skills/scientific-visualization"
sys.path[:0] = [str(SKILL / "scripts"), str(SKILL / "assets")]
from figure_export import export_figure  # noqa: E402
from style_presets import style_context  # noqa: E402

V1 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1"
V3 = PROJECT_ROOT / "artifacts/habitats/prostate_mri_habitats_v1_3"
MM = 1 / 25.4
H_COLORS = ["#D55E00", "#0072B2", "#009E73"]  # Okabe-Ito vermillion, blue, bluish green
H_NAMES = ["H1 restricted-diffusion core", "H2 intermediate", "H3 least restricted"]
H_SHORT = ["H1", "H2", "H3"]
COHORT_STYLE = {
    "Main (n=287)": ("#000000", "o"),
    "High-quality (n=226)": ("#CC79A7", "s"),
    "Legacy, lesion-level grade (n=134)": ("#0072B2", "^"),
}
RUN_DIRS = ["phase8b_focused_models", "phase8b_sensitivity_high_quality", "phase8b_sensitivity_legacy"]
RNG = np.random.default_rng(20261021)


def save(fig, out: Path, name: str, provenance: dict) -> None:
    export_figure(fig, out / name, formats=["png", "pdf"], dpi=300, overwrite=True,
                  provenance=provenance)
    plt.close(fig)


def isup_group(isup: pd.Series) -> pd.Series:
    return pd.Series(np.select([isup >= 4, isup == 3], ["ISUP 4–5", "ISUP 3"], "ISUP 2"), index=isup.index)


def load_main() -> pd.DataFrame:
    t = pd.read_csv(V3 / "phase8b_focused_models/case_table.csv")
    d = pd.read_csv(V3 / "phase7_habitat_maps/lesion_habitat_descriptors.csv")
    a = d[d.panel == "panel_a"].set_index("lesion_key")
    for h in (1, 2, 3):
        for c in ("median_distance_to_lesion_border_mm", "core_fraction", "connected_component_count", "voxel_count"):
            t[f"h{h}_{c}"] = t.lesion_key.map(a[f"h{h}_{c}"])
    t["group"] = isup_group(t.case_ISUP)
    return t


def strip(ax, data, positions, color, size=6, width=0.18):
    for values, x in zip(data, positions):
        jitter = RNG.uniform(-width, width, len(values))
        ax.scatter(np.full(len(values), x) + jitter, values, s=size, color=color, alpha=0.35,
                   linewidths=0, zorder=1)


def boxes(ax, data, positions, colors, widths=0.55):
    parts = ax.boxplot(data, positions=positions, widths=widths, showfliers=False, patch_artist=True,
                       medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=0.8),
                       capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for patch, c in zip(parts["boxes"], colors):
        patch.set_facecolor(matplotlib.colors.to_rgba(c, 0.18))
        patch.set_edgecolor(c)


# ---------------------------------------------------------------- figure 2
def figure2(out: Path, t: pd.DataFrame) -> None:
    with h5py.File(V3 / "phase6_habitat_discovery/habitat_models.h5", "r") as m:
        centroids = np.asarray(m["panels/panel_a/centroids_original_features"])
    fig, axes = plt.subplot_mosaic([["a", "b", "c"]], figsize=(183 * MM, 72 * MM), layout="constrained",
                                   width_ratios=[1.05, 1, 1])
    ax = axes["a"]
    norm = TwoSlopeNorm(vmin=-3, vcenter=0, vmax=4.5)
    im = ax.imshow(centroids, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = centroids[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 2 else "black")
    ax.set_xticks(range(3), ["T2W", "ADC", "HBV"])
    ax.set_yticks(range(3), H_SHORT)
    for tick, c in zip(ax.get_yticklabels(), H_COLORS):
        tick.set_color(c)
        tick.set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Signal vs gland median\n(robust z-score)")
    ax.set_title("a  Imaging profile", loc="left")

    ax = axes["b"]
    data = [t[f"ha_h{h}_fraction"].dropna().values * 100 for h in (1, 2, 3)]
    boxes(ax, data, [1, 2, 3], H_COLORS)
    for k, c in enumerate(H_COLORS):
        strip(ax, [data[k]], [k + 1], c)
    presence = [(t[f"h{h}_voxel_count"] > 0).mean() * 100 for h in (1, 2, 3)]
    for k, p in enumerate(presence):
        ax.text(k + 1, 103, f"in {p:.0f}%\nof lesions", ha="center", va="bottom", fontsize=6.5)
    ax.set_ylim(0, 118)
    ax.set_xticks([1, 2, 3], H_SHORT)
    ax.set_ylabel("Share of lesion volume (%)")
    ax.set_title("b  Habitat composition", loc="left")

    ax = axes["c"]
    data = [t[f"h{h}_median_distance_to_lesion_border_mm"].dropna().values for h in (1, 2, 3)]
    boxes(ax, data, [1, 2, 3], H_COLORS)
    for k, c in enumerate(H_COLORS):
        strip(ax, [data[k]], [k + 1], c)
    ax.set_xticks([1, 2, 3], H_SHORT)
    ax.set_ylabel("Median distance to lesion border (mm)")
    ax.set_ylim(0, np.nanpercentile(np.concatenate(data), 99) * 1.1)
    ax.set_title("c  Spatial position", loc="left")
    save(fig, out, "fig2_habitat_atlas", {
        "data": "Panel A centroids and lesion habitat descriptors, 287 development cases",
        "summary": "box = IQR, line = median, whiskers 1.5 IQR; points = lesions"})


# ---------------------------------------------------------------- figure 3
def figure3(out: Path, t: pd.DataFrame) -> None:
    sel = t[t.ha_lesion_volume_ml >= 0.5].copy()
    rows = []
    for g in ("ISUP 2", "ISUP 3", "ISUP 4–5"):
        part = sel[sel.group == g].copy()
        part["d"] = (part.ha_h1_fraction - part.ha_h1_fraction.median()).abs()
        rows.append(part.sort_values(["d", "case_id"]).head(2))
    rows = pd.concat(rows)
    maps = h5py.File(V3 / "phase7_habitat_maps/habitat_maps.h5", "r")
    fig, axes = plt.subplots(len(rows), 4, figsize=(150 * MM, 36 * MM * len(rows) + 14 * MM),
                             layout="constrained")
    cmap = ListedColormap(H_COLORS)
    for r, row in enumerate(rows.itertuples()):
        lesion = maps["cases"][row.case_id]["lesions"][row.lesion_id]
        idx = np.asarray(lesion["index_zyx"], dtype=np.int64)
        folder = V1 / "phase3_registration/cases" / row.case_id
        img = {m: sitk.GetArrayFromImage(sitk.ReadImage(str(folder / f"{m}_common.nii.gz"))).astype(float)
               for m in ("t2w", "adc", "hbv")}
        gland = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "whole_gland_mask_common.nii.gz"))) > 0
        mask = np.zeros(gland.shape, bool)
        mask[tuple(idx.T)] = True
        lab = np.zeros(gland.shape, np.uint8)
        lab[tuple(idx.T)] = lesion["panels/panel_a/raw_labels"][:]
        z = int(np.bincount(idx[:, 0]).argmax())
        ys, xs = np.nonzero(mask[z])
        half = 30
        cy = int(np.clip((ys.min() + ys.max()) // 2, half, gland.shape[1] - half))
        cx = int(np.clip((xs.min() + xs.max()) // 2, half, gland.shape[2] - half))
        crop = (z, slice(cy - half, cy + half), slice(cx - half, cx + half))
        for c, m in enumerate(("t2w", "adc", "hbv", "hab")):
            ax = axes[r, c]
            base = "t2w" if m == "hab" else m
            lo, hi = np.percentile(img[base][z][gland[z]], [1, 99])
            ax.imshow(img[base][crop], cmap="gray", vmin=lo, vmax=hi)
            if m == "hab":
                ax.imshow(np.ma.masked_equal(lab[crop], 0), cmap=cmap, vmin=1, vmax=3, alpha=0.85,
                          interpolation="nearest")
            else:
                ax.contour(mask[crop], levels=[0.5], colors="#E69F00", linewidths=0.9)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title({"t2w": "T2W", "adc": "ADC", "hbv": "HBV", "hab": "Habitat map"}[m])
        axes[r, 0].set_ylabel(f"{row.group}\nH1 {row.ha_h1_fraction:.0%}", fontsize=7.5)
        outline = [pe.withStroke(linewidth=2.2, foreground="black")]
        axes[r, 3].plot([4, 14], [2 * half - 5] * 2, color="white", lw=1.8, path_effects=outline)  # 10 mm, 1 mm/pixel
        axes[r, 3].text(9, 2 * half - 7, "10 mm", color="white", ha="center", va="bottom", fontsize=6.5,
                        path_effects=outline)
    handles = [Patch(color=c, label=n) for c, n in zip(H_COLORS, H_NAMES)]
    handles.append(Line2D([], [], color="#E69F00", lw=1.2, label="Lesion contour"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False)
    save(fig, out, "fig3_habitat_maps", {
        "selection": "per ISUP group, the two lesions >=0.5 mL closest to the group median H1 fraction",
        "images": "common 1x1x3 mm T2W grid, window = 1st-99th gland percentile, no other adjustment"})


# ---------------------------------------------------------------- figure 4
def rho_ci(values: pd.Series, isup: pd.Series) -> tuple[float, float, float]:
    ok = values.notna()
    v, g = values[ok].values, isup[ok].values
    rho = spearmanr(v, g)[0]
    boot = []
    for _ in range(2000):
        i = RNG.integers(0, len(v), len(v))
        boot.append(spearmanr(v[i], g[i])[0])
    return rho, *np.nanpercentile(boot, [2.5, 97.5])


def figure4(out: Path, t: pd.DataFrame, legacy: pd.DataFrame) -> pd.DataFrame:
    variables = [("ha_h1_fraction", "H1 core fraction (%)", 100), ("ha_h3_fraction", "H3 fraction (%)", 100),
                 ("ha_shannon_entropy", "Habitat entropy (bits)", 1),
                 ("ha_mean_assignment_uncertainty", "Assignment uncertainty", 1)]
    groups = ["ISUP 2", "ISUP 3", "ISUP 4–5"]
    gcolors = ["#56B4E9", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(2, 4, figsize=(183 * MM, 112 * MM), layout="constrained", sharex=True)
    rows = []
    for r, (label, data) in enumerate([("All cases (n=287)", t), ("Legacy, lesion-level grade (n=134)", legacy)]):
        for c, (col, title, scale) in enumerate(variables):
            ax = axes[r, c]
            vals = [data.loc[data.group == g, col].dropna().values * scale for g in groups]
            boxes(ax, vals, [1, 2, 3], ["#444444"] * 3)
            for k in range(3):
                strip(ax, [vals[k]], [k + 1], gcolors[k], size=5)
            rho, lo, hi = rho_ci(data[col], data.case_ISUP)
            rows.append({"cohort": label, "variable": title, "rho": rho, "ci_low": lo, "ci_high": hi, "n": int(data[col].notna().sum())})
            ax.set_title(f"ρ = {rho:+.2f} [{lo:+.2f}, {hi:+.2f}]", fontsize=7.5)
            if r == 0:
                ax.annotate(title, xy=(0.5, 1.22), xycoords="axes fraction", ha="center", fontsize=8.5,
                            fontweight="bold")
            ax.set_xticks([1, 2, 3], ["2", "3", "4–5"])
            if r == 1:
                ax.set_xlabel("ISUP grade group")
        axes[r, 0].set_ylabel(label, fontsize=8)
    save(fig, out, "fig4_habitats_by_grade", {
        "statistic": "Spearman rho with ISUP grade group 2-5; 95% CI from 2,000 case bootstraps (one case per patient)",
        "summary": "box = IQR, whiskers 1.5 IQR; points = lesions"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure 5
def figure5(out: Path) -> None:
    pred = pd.read_csv(V3 / "phase8b_focused_models/out_of_fold_predictions.csv")
    metrics = pd.read_csv(V3 / "phase8b_focused_models/model_metrics.csv")
    fig, axes = plt.subplot_mosaic([["a", "b"]], figsize=(183 * MM, 82 * MM), layout="constrained",
                                   width_ratios=[1, 1.35])
    ax = axes["a"]
    styles = {"M1_clinical_pirads": ("Clinical + PI-RADS", "#000000", "-"),
              "M2_clinical_pirads_radc": ("+ relative ADC", "#0072B2", "--"),
              "M3_clinical_pirads_habitats": ("+ habitats", "#D55E00", "-"),
              "M5_habitats_only": ("Habitats alone", "#D55E00", ":")}
    for model, (label, color, ls) in styles.items():
        part = pred[(pred.endpoint == "aggressive_cspca") & (pred.model == model)]
        row = metrics[(metrics.endpoint == "aggressive_cspca") & (metrics.model == model)].iloc[0]
        fpr, tpr, _ = roc_curve(part.y_true, part.probability)
        ax.plot(fpr, tpr, color=color, ls=ls, lw=1.3,
                label=f"{label}  {row.auc:.2f} ({row.auc_ci_low:.2f}–{row.auc_ci_high:.2f})")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.7, ls=(0, (2, 2)))
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6.8, title="AUC (95% CI), ISUP ≥3, n=287",
              title_fontsize=6.8)
    ax.set_title("a  Discrimination of ISUP ≥3", loc="left")

    ax = axes["b"]
    contrasts = [("M1_clinical_pirads_vs_M0_clinical", "PI-RADS over clinical\n(reference)"),
                 ("M2_clinical_pirads_radc_vs_M1_clinical_pirads", "Relative ADC over\nclinical + PI-RADS"),
                 ("M3_clinical_pirads_habitats_vs_M1_clinical_pirads", "Habitats over\nclinical + PI-RADS"),
                 ("M4_clinical_pirads_radc_habitats_vs_M2_clinical_pirads_radc", "Habitats over\nclinical + PI-RADS + rADC")]
    for j, ((cohort, (color, marker)), folder) in enumerate(zip(COHORT_STYLE.items(), RUN_DIRS)):
        r = pd.read_csv(V3 / folder / "repeated_cv_deltas.csv")
        r = r[r.endpoint == "aggressive_cspca"]
        for i, (key, _) in enumerate(contrasts):
            dlt = r.loc[r.contrast == key, "delta_auc"]
            y = len(contrasts) - 1 - i + (1 - j) * 0.22
            ax.errorbar(dlt.mean(), y, xerr=[[dlt.mean() - dlt.quantile(0.025)], [dlt.quantile(0.975) - dlt.mean()]],
                        fmt=marker, color=color, ms=4, capsize=2, lw=0.9, label=cohort if i == 0 else None)
    ax.set_yticks(range(len(contrasts))[::-1], [c[1] for c in contrasts], fontsize=7)
    ax.axvline(0, color="0.4", lw=0.7)
    ax.axvline(0.03, color="#D55E00", lw=0.8, ls=(0, (3, 2)))
    ax.text(0.034, -0.75, "prespecified threshold +0.03", fontsize=6.3, color="#D55E00", va="center")
    ax.set_ylim(-1.0, len(contrasts) - 0.5)
    ax.set_xlabel("Change in AUC (mean; central 95% of 20 CV repeats)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6.8, ncol=1)
    ax.set_title("b  Added value over clinical assessment", loc="left")
    save(fig, out, "fig5_clinical_value", {
        "estimates": "pooled out-of-fold predictions, protocol folds; deltas over 20 repeated grouped 5-fold CV"})


# ---------------------------------------------------------------- figure 6
def figure6(out: Path) -> None:
    km = pd.read_csv(V3 / "phase6_habitat_discovery/k_selection_metrics.csv")
    with h5py.File(V3 / "phase6_habitat_discovery/habitat_models.h5", "r") as m:
        dev = np.asarray(m["panels/panel_a/development_cluster_prevalence"]) * 100
        ext = np.asarray(m["panels/panel_a/external_cluster_prevalence"]) * 100
    flags = pd.read_csv(V1 / "lesion_dwi_offset/lesion_dwi_correspondence_flags.csv")
    fig, axes = plt.subplot_mosaic([["a", "b", "c"]], figsize=(183 * MM, 66 * MM), layout="constrained",
                                   width_ratios=[1, 0.9, 1.2])
    ax = axes["a"]
    for panel, color, marker, label in (("panel_a", "#000000", "o", "Intensity habitats (Panel A)"),
                                        ("panel_b", "#CC79A7", "s", "+ local texture (Panel B)")):
        part = km[km.panel == panel]
        ax.plot(part.k, part.bootstrap_adjusted_rand_index_median, marker=marker, color=color, lw=1, ms=4, label=label)
        ch = part[part.selected]
        ax.scatter(ch.k, ch.bootstrap_adjusted_rand_index_median, s=90, facecolors="none", edgecolors=color, lw=0.9)
    ax.axhline(0.8, color="0.5", lw=0.8, ls=(0, (3, 2)))
    ax.text(2.0, 0.79, "prespecified gate 0.80", ha="left", va="top", fontsize=6.3, color="0.35")
    ax.set(xlabel="Number of habitats k", ylabel="Bootstrap agreement (median ARI)", xticks=range(2, 7))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6.5)
    ax.set_title("a  Stability", loc="left")

    ax = axes["b"]
    x = np.arange(3)
    ax.bar(x - 0.19, dev, 0.36, color=H_COLORS, edgecolor="black", lw=0.5, label="PI-CAI development")
    ax.bar(x + 0.19, ext, 0.36, color=H_COLORS, edgecolor="black", lw=0.5, hatch="///", alpha=0.6,
           label="Prostate158, frozen model")
    ax.set(xticks=x, xticklabels=H_SHORT, ylabel="Voxel prevalence (%)", ylim=(0, 62))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6.5)
    ax.set_title("b  Transfer to external data", loc="left")

    ax = axes["c"]
    names = {"legacy_resampled": "PI-CAI legacy", "pooch25": "PI-CAI Pooch25", "prostate158_reader1": "Prostate158"}
    order = list(names)
    data = [flags.loc[flags.annotation_variant == v, "joint_contrast_at_zero"].values for v in order]
    boxes(ax, data, [1, 2, 3], ["#444444"] * 3)
    strip(ax, data, [1, 2, 3], "#0072B2", size=4)
    ax.axhline(1.5, color="#D55E00", lw=0.8, ls=(0, (3, 2)))
    for k, v in enumerate(order):
        low = (flags.loc[flags.annotation_variant == v, "joint_contrast_at_zero"] < 1.5).mean() * 100
        ax.text(k + 1, 8.6, f"{low:.0f}% < 1.5", ha="center", fontsize=6.5, color="#D55E00")
    ax.set(xticks=[1, 2, 3], ylim=(-1.5, 9.4), ylabel="Lesion contrast inside mask\n(ADC + HBV, gland SD units)")
    ax.set_xticklabels([names[v] for v in order], fontsize=7)
    ax.set_title("c  Mask–diffusion correspondence", loc="left")
    save(fig, out, "fig6_robustness", {"stability": "median ARI over 200 patient bootstraps",
                                        "correspondence": "all 440 processed cases"})


# ---------------------------------------------------------------- figure 7
def figure7(out: Path) -> pd.DataFrame:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts/habitats"))
    from analyze_contour_robustness import icc_a1

    ph = pd.read_csv(V3 / "contour_robustness/contour_phenotypes.csv")
    descriptors = [("volume_ml", "Lesion volume", True), ("h1_volume_ml", "H1 core volume", True),
                   ("h1_fraction", "H1 share", False), ("h2_fraction", "H2 share", False),
                   ("h3_fraction", "H3 share", False), ("entropy", "Habitat entropy", False),
                   ("mean_uncertainty", "Assignment uncertainty", False),
                   ("dwi_contrast", "Diffusion contrast in contour", False)]
    comparisons = [("adc_reader1", "adc_reader2", "Reader 1 vs reader 2 (ADC), n=86", "#000000", "o"),
                   ("adc_reader1", "t2_reader1", "ADC vs T2W contour (reader 1), n=101", "#CC79A7", "s")]
    rows = []
    fig, axes = plt.subplot_mosaic([["a", "b"], ["c", "c"]], figsize=(183 * MM, 165 * MM), layout="constrained",
                                   width_ratios=[1.3, 1], height_ratios=[1.1, 1])
    ax = axes["a"]
    pairs = {}
    for j, (a, b, label, color, marker) in enumerate(comparisons):
        pa, pb = ph[ph.contour == a].set_index("case_id"), ph[ph.contour == b].set_index("case_id")
        common = [c for c in pa.index.intersection(pb.index) if pa.loc[c, "voxels"] >= 20 and pb.loc[c, "voxels"] >= 20]
        pairs[a, b] = (pa.loc[common], pb.loc[common])
        for i, (col, name, log) in enumerate(descriptors):
            x, y = pa.loc[common, col].astype(float), pb.loc[common, col].astype(float)
            ok = x.notna() & y.notna()
            x, y = (np.log1p(10 * x[ok]), np.log1p(10 * y[ok])) if log else (x[ok], y[ok])
            icc = icc_a1(x.values, y.values)
            rows.append({"comparison": label, "descriptor": name, "icc": icc, "n": int(ok.sum())})
            ax.scatter(icc, len(descriptors) - 1 - i + (0.5 - j) * 0.3, color=color, marker=marker, s=22,
                       label=label if i == 0 else None, zorder=3)
    ax.set_yticks(range(len(descriptors))[::-1], [d[1] for d in descriptors])
    ax.axvline(0.75, color="0.6", lw=0.7, ls=(0, (3, 2)))
    ax.set(xlim=(0.4, 1.0), xlabel="Agreement between contours (ICC)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), frameon=False, fontsize=6.5)
    ax.set_title("a  Phenotype under different contours", loc="left")

    ax = axes["b"]
    pa, pb = pairs["adc_reader1", "adc_reader2"]
    ax.scatter(pa.h1_volume_ml, pb.h1_volume_ml, s=10, color=H_COLORS[0], alpha=0.7, label="H1 core")
    ax.scatter(pa.volume_ml, pb.volume_ml, s=10, facecolors="none", edgecolors="0.4", lw=0.6, label="Whole lesion")
    lim = (0.005, 30)
    ax.plot(lim, lim, color="0.5", lw=0.7, ls=(0, (2, 2)))
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Reader 1 volume (mL)", ylabel="Reader 2 volume (mL)",
           aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, fontsize=6.5, ncol=2)
    ax.set_title("b  Inter-reader volumes", loc="left")

    ax = axes["c"]
    main = pd.read_csv(V3 / "phase8c_core_zone_main/case_table.csv")
    legacy = pd.read_csv(V3 / "phase8c_core_zone_legacy/case_table.csv")
    entries = []
    for cohort, data, marker in (("All", main, "o"), ("Lesion-level grade", legacy, "^")):
        for zone, zlabel in ((1.0, "Peripheral"), (0.0, "Transition")):
            part = data[data.zone_pz == zone]
            for col, var, color in (("ha_h1_fraction", "H1 share", H_COLORS[0]), ("radc_median", "Relative ADC (−)", "#0072B2")):
                v = part[col].values * (-1 if col == "radc_median" else 1)
                rho, lo, hi = rho_ci(pd.Series(v), part.case_ISUP.reset_index(drop=True))
                entries.append({"cohort": cohort, "zone": zlabel, "variable": var, "n": len(part),
                                "rho": rho, "ci_low": lo, "ci_high": hi, "marker": marker, "color": color})
    e = pd.DataFrame(entries)
    labels = [f"{r.zone}, {r.cohort.lower()} (n={r.n})" for r in e.drop_duplicates(["cohort", "zone"]).itertuples()]
    for k, (key, grp) in enumerate(e.groupby(["cohort", "zone"], sort=False)):
        for j, r in enumerate(grp.itertuples()):
            y = len(labels) - 1 - k + (0.5 - j) * 0.3
            ax.errorbar(r.rho, y, xerr=[[r.rho - r.ci_low], [r.ci_high - r.rho]], fmt=r.marker, color=r.color,
                        ms=4, capsize=2, lw=0.9)
    ax.set_yticks(range(len(labels))[::-1], labels, fontsize=6.8)
    ax.axvline(0, color="0.4", lw=0.7)
    ax.set_xlabel("Spearman ρ with ISUP grade group (95% CI)")
    handles = [Line2D([], [], color=H_COLORS[0], marker="s", lw=0, label="H1 share"),
               Line2D([], [], color="#0072B2", marker="s", lw=0, label="Relative ADC (sign inverted)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=6.5, ncol=2)
    ax.set_title("c  Association with grade by zone", loc="left")
    save(fig, out, "fig7_contours_and_zone", {
        "a": "ICC(A,1); volumes on log scale; Prostate158, no outcome data",
        "c": "Spearman rho, 2,000 bootstrap samples; zone by majority of lesion voxels in automated zonal mask"})
    return pd.concat([pd.DataFrame(rows), e.drop(columns=["marker", "color"])], ignore_index=True)


# ---------------------------------------------------------------- supplementary
def figure_s1(out: Path) -> None:
    m = pd.read_csv(V1 / "phase8_clinical_validation/model_metrics.csv")
    m = m[(m.analysis_set == "panel_b_set") & (m.endpoint == "aggressive_cspca") & (m.algorithm == "elastic_net")]
    names = {"clinical_only": "Clinical", "whole_lesion_radiomics": "Whole-lesion radiomics (293 features)",
             "lesion_intensity_median": "Lesion median intensities", "panel_a_habitats": "Panel A habitat descriptors (57)",
             "panel_b_habitats": "Panel B habitat descriptors (72)", "clinical_plus_panel_b_habitats": "Clinical + Panel B",
             "clinical_plus_panel_a_habitats": "Clinical + Panel A", "clinical_plus_whole_lesion_radiomics": "Clinical + whole-lesion radiomics",
             "clinical_plus_pirads": "Clinical + PI-RADS", "pirads_plus_panel_b_habitats": "PI-RADS + Panel B"}
    m = m.sort_values("auc")
    fig, ax = plt.subplots(figsize=(150 * MM, 80 * MM), layout="constrained")
    y = np.arange(len(m))
    ax.errorbar(m.auc, y, xerr=[m.auc - m.auc_ci_low, m.auc_ci_high - m.auc], fmt="o", color="#000000", ms=3.5, capsize=2, lw=0.8)
    ax.set_yticks(y, [names[f] for f in m.feature_set], fontsize=7)
    ax.axvline(0.5, color="0.5", lw=0.7, ls=(0, (2, 2)))
    ax.set_xlabel("AUC for ISUP ≥3 (95% patient-bootstrap CI), n=235")
    save(fig, out, "figS1_high_dimensional_models", {"models": "elastic net with nested tuning"})


def figure_s2(out: Path) -> None:
    variables = {"psad": "PSA density", "pirads_max": "PI-RADS (max)", "ha_lesion_volume_ml": "Lesion volume",
                 "radc_median": "Relative ADC (median)", "ha_h1_fraction": "H1 core fraction",
                 "ha_h3_fraction": "H3 fraction", "ha_shannon_entropy": "Habitat entropy",
                 "ha_mean_assignment_uncertainty": "Assignment uncertainty"}
    fig, ax = plt.subplots(figsize=(150 * MM, 85 * MM), layout="constrained")
    labels = list(variables.values())
    for j, ((cohort, (color, marker)), folder) in enumerate(zip(COHORT_STYLE.items(), RUN_DIRS)):
        t = pd.read_csv(V3 / folder / "case_table.csv")
        aucs = [roc_auc_score(t.aggressive_cspca[t[c].notna()], t[c].dropna()) for c in variables]
        ax.scatter(aucs, np.arange(len(labels))[::-1] + (1 - j) * 0.2, color=color, marker=marker, s=18, label=cohort)
    ax.axvline(0.5, color="0.5", lw=0.7)
    ax.set_yticks(np.arange(len(labels))[::-1], labels, fontsize=7)
    ax.set(xlim=(0.3, 0.7), xlabel="Univariate AUC for ISUP ≥3 (<0.5: lower values in ISUP ≥3)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=6.5, ncol=3)
    save(fig, out, "figS2_univariate", {"statistic": "Mann-Whitney AUC"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/habitats_paper/figures")
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    t = load_main()
    legacy = pd.read_csv(V3 / "phase8b_sensitivity_legacy/case_table.csv")
    legacy["group"] = isup_group(legacy.case_ISUP)
    with style_context("default", palette_name="okabe_ito_on_white"):
        plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                             "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                             "axes.spines.top": False, "axes.spines.right": False})
        figure2(out, t)
        figure3(out, t)
        figure4(out, t, legacy).to_csv(out / "fig4_spearman.csv", index=False)
        figure5(out)
        figure6(out)
        figure_s1(out)
        figure_s2(out)
        figure7(out).to_csv(out / "fig7_values.csv", index=False)
    print(sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
