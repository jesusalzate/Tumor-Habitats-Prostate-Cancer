#!/usr/bin/env python3
"""Build English figures and tables for the habitat study report.

Reads existing outputs (phases 1-8b, variant v1_3) and writes PNG figures and
CSV tables into one report folder. It fits nothing new.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib.patches import FancyBboxPatch, Patch
from sklearn.metrics import roc_auc_score, roc_curve

try:
    from .build_phase5_feature_panels import resolve_project_path
except ImportError:
    from build_phase5_feature_panels import resolve_project_path


V1 = "artifacts/habitats/prostate_mri_habitats_v1/"
V3 = "artifacts/habitats/prostate_mri_habitats_v1_3/"
HABITAT_COLORS = ["#D85A30", "#7F77DD", "#1D9E75"]
RUNS = {
    "Main (n=287)": "phase8b_focused_models",
    "High-quality (n=226)": "phase8b_sensitivity_high_quality",
    "Legacy only (n=134)": "phase8b_sensitivity_legacy",
}
MODEL_LABELS = {
    "M0_clinical": "M0 Clinical",
    "M1_clinical_pirads": "M1 Clinical + PI-RADS",
    "M2_clinical_pirads_radc": "M2 M1 + rADC",
    "M3_clinical_pirads_habitats": "M3 M1 + habitats",
    "M4_clinical_pirads_radc_habitats": "M4 M2 + habitats",
    "M5_habitats_only": "M5 Habitats only",
    "M6_radc_only": "M6 rADC only",
}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def path(relative: str) -> Path:
    return resolve_project_path(relative)


def box(ax, x, y, w, h, text, color="#F1EFE8", edge="#5F5E5A", size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor=color, edgecolor=edge, linewidth=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#5F5E5A", lw=0.8))


def figure_flow(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    main = [
        (0.88, "PI-CAI public training set\n1,500 bpMRI examinations"),
        (0.73, "csPCa (ISUP ≥2) with human expert lesion annotation\n425 cases (220 legacy, 205 Pooch25)"),
        (0.58, "Development partition (patient-level, seed 42)\n340 cases"),
        (0.43, "Passed image/mask QC and common-grid resampling\n339 cases (1 excluded: lesion outside ADC/HBV FOV)"),
        (0.28, "Passed visual registration review\n287 cases (52 excluded)  →  main analysis"),
        (0.13, "High mask–DWI correspondence, lesion ≥64 voxels\n226 cases  →  sensitivity analysis"),
    ]
    for y, text in main:
        box(ax, 0.05, y - 0.05, 0.58, 0.1, text, color="#EEEDFE", edge="#534AB7")
    for (y1, _), (y2, _) in zip(main[:-1], main[1:]):
        arrow(ax, 0.34, y1 - 0.05, 0.34, y2 + 0.05)
    box(ax, 0.70, 0.53, 0.27, 0.1, "Locked test partition\n85 cases (not processed)", color="#FAEEDA", edge="#854F0B")
    arrow(ax, 0.63, 0.63, 0.70, 0.60)
    box(ax, 0.70, 0.08, 0.27, 0.1, "Legacy annotations only\n134 cases  →  sensitivity", color="#E1F5EE", edge="#0F6E56")
    arrow(ax, 0.63, 0.10, 0.70, 0.13)
    box(ax, 0.70, 0.83, 0.27, 0.1, "Prostate158 (external)\n101 cases, technical\ntransfer only", color="#E1F5EE", edge="#0F6E56")
    fig.savefig(out / "fig1_study_flow.png")
    plt.close(fig)


def figure_habitats(out: Path) -> None:
    models = h5py.File(path(V3 + "phase6_habitat_discovery/habitat_models.h5"), "r")
    group = models["panels/panel_a"]
    centroids = np.asarray(group["centroids_original_features"])
    dev = np.asarray(group["development_cluster_prevalence"])
    ext = np.asarray(group["external_cluster_prevalence"])
    kmetrics = pd.read_csv(path(V3 + "phase6_habitat_discovery/k_selection_metrics.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 0.9, 1.1]})
    ax = axes[0]
    width = 0.25
    for h in range(3):
        ax.bar(np.arange(3) + (h - 1) * width, centroids[h], width, color=HABITAT_COLORS[h], label=f"H{h + 1}")
    ax.axhline(0, color="0.4", lw=0.6)
    ax.set_xticks(range(3), ["T2W", "ADC", "HBV"])
    ax.set_ylabel("Centroid (robust z-score within gland)")
    ax.set_title("a  Panel A habitat centroids", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    bottom = np.zeros(2)
    for h in range(3):
        values = np.array([dev[h], ext[h]]) * 100
        ax.bar([0, 1], values, bottom=bottom, color=HABITAT_COLORS[h], width=0.55)
        for x, v, b in zip([0, 1], values, bottom):
            ax.text(x, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += values
    ax.set_xticks([0, 1], ["PI-CAI\ndevelopment", "Prostate158\n(frozen model)"])
    ax.set_ylabel("Voxel prevalence (%)")
    ax.set_title("b  Habitat prevalence", loc="left", fontsize=9)

    ax = axes[2]
    for panel, marker, label in (("panel_a", "o", "Panel A (intensity)"), ("panel_b", "s", "Panel B (+ local radiomics)")):
        part = kmetrics[kmetrics["panel"] == panel]
        ax.plot(part["k"], part["bootstrap_adjusted_rand_index_median"], marker=marker, label=label)
        chosen = part[part["selected"]]
        ax.scatter(chosen["k"], chosen["bootstrap_adjusted_rand_index_median"], s=110,
                   facecolors="none", edgecolors="black", linewidths=0.8)
    ax.axhline(0.80, color="#A32D2D", ls=":", lw=0.9)
    ax.text(2.0, 0.795, "acceptance gate 0.80", ha="left", va="top", fontsize=7, color="#A32D2D")
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Median bootstrap ARI")
    ax.set_title("c  Stability and selected k (circled)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig2_habitat_definition.png")
    plt.close(fig)


def read(p: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(p))).astype(np.float32)


def overlay_row(axes, case_id: str, lesion_id: str, maps: h5py.File, label: str, margin: int = 20) -> None:
    lesion = maps["cases"][case_id]["lesions"][lesion_id]
    index = np.asarray(lesion["index_zyx"], dtype=np.int64)
    folder = path(V1 + "phase3_registration/cases") / case_id
    images = {m: read(folder / f"{m}_common.nii.gz") for m in ("t2w", "adc", "hbv")}
    gland = read(folder / "whole_gland_mask_common.nii.gz") > 0
    mask = np.zeros(images["t2w"].shape, dtype=bool)
    mask[index[:, 0], index[:, 1], index[:, 2]] = True
    labels = np.zeros(mask.shape, dtype=np.uint8)
    labels[index[:, 0], index[:, 1], index[:, 2]] = lesion["panels"]["panel_a"]["raw_labels"][:]
    uncertainty = np.full(mask.shape, np.nan, dtype=np.float32)
    uncertainty[index[:, 0], index[:, 1], index[:, 2]] = lesion["panels"]["panel_a"]["uncertainty"][:]
    z = int(np.bincount(index[:, 0]).argmax())
    rows, cols = np.nonzero(mask[z])
    # Square crop of fixed size around the lesion, so every panel has the same shape.
    half = int(max(rows.max() - rows.min(), cols.max() - cols.min()) / 2) + margin
    cy, cx = int((rows.min() + rows.max()) / 2), int((cols.min() + cols.max()) / 2)
    cy = min(max(cy, half), mask.shape[1] - half)
    cx = min(max(cx, half), mask.shape[2] - half)
    crop = (z, slice(cy - half, cy + half), slice(cx - half, cx + half))

    def window(m):
        values = images[m][z][gland[z]]
        return np.percentile(values, [1, 99])

    for ax, m in zip(axes[:3], ("t2w", "adc", "hbv")):
        lo, hi = window(m)
        ax.imshow(images[m][crop], cmap="gray", vmin=lo, vmax=hi)
        ax.contour(mask[crop], levels=[0.5], colors="#EF9F27", linewidths=0.9)
    lo, hi = window("t2w")
    axes[3].imshow(images["t2w"][crop], cmap="gray", vmin=lo, vmax=hi)
    axes[3].imshow(np.ma.masked_equal(labels[crop], 0), cmap=matplotlib.colors.ListedColormap(HABITAT_COLORS),
                   vmin=1, vmax=3, alpha=0.8, interpolation="nearest")
    axes[4].imshow(images["t2w"][crop], cmap="gray", vmin=lo, vmax=hi)
    shown = axes[4].imshow(np.ma.masked_invalid(uncertainty[crop]), cmap="magma", vmin=0, vmax=1,
                           interpolation="nearest")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_ylabel(label, fontsize=8)
    return shown


def figure_overlays(out: Path) -> None:
    table = pd.read_csv(path(V3 + "phase8b_focused_models/case_table.csv"))
    table = table[table["ha_lesion_volume_ml"] >= 0.5].copy()
    table["group"] = np.select([table["case_ISUP"] >= 4, table["case_ISUP"] == 3], ["ISUP 4–5", "ISUP 3"], "ISUP 2")
    chosen = []
    for g in ("ISUP 2", "ISUP 3", "ISUP 4–5"):
        part = table[table["group"] == g].copy()
        part["d"] = (part["ha_h1_fraction"] - part["ha_h1_fraction"].median()).abs()
        chosen.append(part.sort_values(["d", "case_id"]).head(2))
    chosen = pd.concat(chosen)
    maps = h5py.File(path(V3 + "phase7_habitat_maps/habitat_maps.h5"), "r")
    fig, axes = plt.subplots(len(chosen), 5, figsize=(9.5, 1.95 * len(chosen) + 0.9))
    for i, row in enumerate(chosen.itertuples()):
        shown = overlay_row(axes[i], row.case_id, row.lesion_id, maps,
                            f"{row.group}\nH1 {row.ha_h1_fraction:.0%}")
    for ax, title in zip(axes[0], ["T2W", "ADC", "HBV", "Panel A habitats", "Assignment uncertainty"]):
        ax.set_title(title, fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.96, bottom=0.08, wspace=0.04, hspace=0.06)
    cax = fig.add_axes([0.90, 0.35, 0.015, 0.3])
    bar = fig.colorbar(shown, cax=cax)
    bar.set_label("Assignment uncertainty", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    handles = [Patch(color=c, label=n) for c, n in zip(
        HABITAT_COLORS, ["H1 lowest ADC / highest HBV", "H2 intermediate ADC / lowest HBV", "H3 highest ADC / highest T2W"])]
    handles.append(Patch(facecolor="none", edgecolor="#EF9F27", label="Lesion contour"))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.48, 0.0))
    fig.savefig(out / "fig3_habitat_overlays.png")
    plt.close(fig)


def figure_correspondence(out: Path) -> None:
    flags = pd.read_csv(path(V1 + "lesion_dwi_offset/lesion_dwi_correspondence_flags.csv"))
    names = {"legacy_resampled": "PI-CAI legacy", "pooch25": "PI-CAI Pooch25", "prostate158_reader1": "Prostate158"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    order = list(names)
    data = [flags.loc[flags["annotation_variant"] == v, "joint_contrast_at_zero"] for v in order]
    ax.boxplot(data, vert=False, tick_labels=[names[v] for v in order], widths=0.5, showfliers=False)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(d, i + 1 + rng.uniform(-0.18, 0.18, len(d)), s=5, alpha=0.4, color="#534AB7")
    ax.axvline(1.5, color="#A32D2D", ls=":", lw=0.9)
    ax.set_xlabel("Mask–DWI contrast (gland robust-SD units)")
    ax.set_title("a  Lesion contrast inside the mask on ADC + HBV", loc="left", fontsize=9)
    ax = axes[1]
    summary = flags.groupby("annotation_variant").agg(
        n=("case_id", "size"), low=("low_correspondence", "sum"),
        shift=("consistent_shift", "sum"), visual=("visual_excluded", "sum")).loc[order]
    x = np.arange(len(order))
    for j, (col, color, label) in enumerate([("visual", "#888780", "Visual review: identity rejected"),
                                             ("low", "#D85A30", "Low correspondence (<1.5)"),
                                             ("shift", "#1D9E75", "Consistent ADC=HBV shift ≥3 mm")]):
        ax.bar(x + (j - 1) * 0.26, summary[col] / summary["n"] * 100, 0.26, color=color, label=label)
    ax.set_xticks(x, [names[v] for v in order], fontsize=8)
    ax.set_ylabel("Cases (%)")
    ax.set_title("b  Flagged cases by annotation source", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.tight_layout()
    fig.savefig(out / "fig4_mask_dwi_correspondence.png")
    plt.close(fig)


def figure_roc(out: Path) -> None:
    pred = pd.read_csv(path(V3 + "phase8b_focused_models/out_of_fold_predictions.csv"))
    metrics = pd.read_csv(path(V3 + "phase8b_focused_models/model_metrics.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, endpoint, title in zip(axes, ["aggressive_cspca", "high_grade_cspca"],
                                   ["a  ISUP ≥3 vs ISUP 2", "b  ISUP ≥4 vs ISUP 2–3"]):
        for model in ["M0_clinical", "M1_clinical_pirads", "M2_clinical_pirads_radc",
                      "M3_clinical_pirads_habitats", "M5_habitats_only", "M6_radc_only"]:
            part = pred[(pred.endpoint == endpoint) & (pred.model == model)]
            row = metrics[(metrics.endpoint == endpoint) & (metrics.model == model)].iloc[0]
            fpr, tpr, _ = roc_curve(part.y_true, part.probability)
            ax.plot(fpr, tpr, lw=1.2,
                    label=f"{MODEL_LABELS[model]}: {row.auc:.2f} ({row.auc_ci_low:.2f}–{row.auc_ci_high:.2f})")
        ax.plot([0, 1], [0, 1], color="0.7", ls="--", lw=0.8)
        ax.set_xlabel("1 − specificity")
        ax.set_ylabel("Sensitivity")
        ax.set_title(title, loc="left", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig5_roc_main.png")
    plt.close(fig)


def figure_deltas(out: Path) -> pd.DataFrame:
    contrasts = {
        "M1_clinical_pirads_vs_M0_clinical": "PI-RADS over clinical (M1 − M0)",
        "M2_clinical_pirads_radc_vs_M1_clinical_pirads": "rADC over M1 (M2 − M1)",
        "M3_clinical_pirads_habitats_vs_M1_clinical_pirads": "Habitats over M1 (M3 − M1)",
        "M4_clinical_pirads_radc_habitats_vs_M2_clinical_pirads_radc": "Habitats over M2 (M4 − M2)",
    }
    rows = []
    for run, folder in RUNS.items():
        r = pd.read_csv(path(V3 + folder + "/repeated_cv_deltas.csv"))
        r = r[r.endpoint == "aggressive_cspca"]
        for key, label in contrasts.items():
            d = r.loc[r.contrast == key, "delta_auc"]
            rows.append({"analysis": run, "contrast": label, "mean": d.mean(),
                         "p2.5": d.quantile(0.025), "p97.5": d.quantile(0.975),
                         "fraction_positive": (d > 0).mean()})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    colors = ["#534AB7", "#D85A30", "#1D9E75"]
    labels = list(contrasts.values())
    for j, run in enumerate(RUNS):
        part = table[table.analysis == run].set_index("contrast").loc[labels]
        y = np.arange(len(labels))[::-1] + (1 - j) * 0.22
        ax.errorbar(part["mean"], y, xerr=[part["mean"] - part["p2.5"], part["p97.5"] - part["mean"]],
                    fmt="o", color=colors[j], ms=4, capsize=2, lw=0.9, label=run)
    ax.set_yticks(np.arange(len(labels))[::-1], labels)
    ax.axvline(0, color="0.4", lw=0.7)
    ax.axvline(0.03, color="#A32D2D", ls=":", lw=0.9)
    ax.text(0.032, -0.55, "prespecified +0.03 threshold", fontsize=7, color="#A32D2D", va="center")
    ax.set_xlabel("ΔAUC, ISUP ≥3 (mean and 2.5–97.5th percentile over 20 repeated 5-fold CV)")
    ax.set_ylim(-0.8, len(labels) - 0.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "fig6_incremental_value.png")
    plt.close(fig)
    return table


def figure_univariate(out: Path) -> pd.DataFrame:
    variables = {
        "psad": "PSA density", "pirads_max": "PI-RADS (max)", "ha_lesion_volume_ml": "Lesion volume",
        "radc_median": "rADC median", "radc_p10": "rADC 10th percentile", "ha_h1_fraction": "H1 fraction",
        "ha_h3_fraction": "H3 fraction", "ha_shannon_entropy": "Habitat entropy",
        "ha_mean_assignment_uncertainty": "Assignment uncertainty",
    }
    rows = []
    for run, folder in RUNS.items():
        t = pd.read_csv(path(V3 + folder + "/case_table.csv"))
        for col, label in variables.items():
            ok = t[col].notna()
            rows.append({"analysis": run, "variable": label,
                         "auc": roc_auc_score(t.aggressive_cspca[ok], t[col][ok]), "n": int(ok.sum())})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    colors = ["#534AB7", "#D85A30", "#1D9E75"]
    labels = list(variables.values())
    for j, run in enumerate(RUNS):
        part = table[table.analysis == run].set_index("variable").loc[labels]
        ax.scatter(part["auc"], np.arange(len(labels))[::-1] + (1 - j) * 0.2, color=colors[j], s=22, label=run)
    ax.axvline(0.5, color="0.4", lw=0.7)
    ax.set_yticks(np.arange(len(labels))[::-1], labels)
    ax.set_xlim(0.3, 0.7)
    ax.set_xlabel("Univariate AUC for ISUP ≥3 (values <0.5: lower in ISUP ≥3)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "fig7_univariate.png")
    plt.close(fig)
    return table


def figure_phase8_v1(out: Path) -> None:
    m = pd.read_csv(path(V1 + "phase8_clinical_validation/model_metrics.csv"))
    m = m[(m.analysis_set == "panel_b_set") & (m.endpoint == "aggressive_cspca") & (m.algorithm == "elastic_net")]
    names = {"clinical_only": "Clinical", "whole_lesion_radiomics": "Whole-lesion radiomics (293)",
             "lesion_intensity_median": "Lesion median intensities", "panel_a_habitats": "Panel A habitats (57)",
             "panel_b_habitats": "Panel B habitats (72)", "clinical_plus_panel_b_habitats": "Clinical + Panel B",
             "clinical_plus_panel_a_habitats": "Clinical + Panel A",
             "clinical_plus_whole_lesion_radiomics": "Clinical + whole-lesion",
             "clinical_plus_pirads": "Clinical + PI-RADS", "pirads_plus_panel_b_habitats": "PI-RADS + Panel B"}
    m = m.sort_values("auc")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(m))
    ax.errorbar(m.auc, y, xerr=[m.auc - m.auc_ci_low, m.auc_ci_high - m.auc], fmt="o", color="#534AB7",
                ms=4, capsize=2, lw=0.9)
    ax.set_yticks(y, [names[f] for f in m.feature_set], fontsize=8)
    ax.axvline(0.5, color="0.4", lw=0.7)
    ax.set_xlabel("Pooled out-of-fold AUC, ISUP ≥3 (95% patient bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out / "figS1_high_dimensional_models.png")
    plt.close(fig)


def tables(out: Path) -> None:
    t = pd.read_csv(path(V3 + "phase8b_focused_models/case_table.csv"))
    t["group"] = np.where(t.case_ISUP >= 3, "ISUP >=3", "ISUP 2")
    rows = []

    def q(s, d=1):
        s = s.dropna()
        return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}–{s.quantile(.75):.{d}f})"

    for col, label, d in [("patient_age", "Age, years", 0), ("psa", "PSA, ng/mL", 1), ("psad", "PSA density, ng/mL/cc", 2),
                          ("prostate_volume", "Prostate volume, mL", 0), ("ha_lesion_volume_ml", "Index lesion volume, mL", 2),
                          ("radc_median", "rADC (median)", 2)]:
        rows.append([label, q(t[col], d)] + [q(t.loc[t.group == g, col], d) for g in ("ISUP 2", "ISUP >=3")])
    for col, label in [("pirads_max", "PI-RADS max"), ("center", "Center"), ("annotation_variant", "Annotation source")]:
        for value, part in t.groupby(col):
            rows.append([f"{label}: {value}", f"{len(part)}"] +
                        [f"{(part.group == g).sum()}" for g in ("ISUP 2", "ISUP >=3")])
    pd.DataFrame(rows, columns=["Characteristic", "All (n=287)", "ISUP 2 (n=156)", "ISUP ≥3 (n=131)"]).to_csv(
        out / "table1_cohort.csv", index=False)
    frames = []
    for run, folder in RUNS.items():
        m = pd.read_csv(path(V3 + folder + "/model_metrics.csv"))
        m["analysis"] = run
        frames.append(m)
    pd.concat(frames).to_csv(out / "table2_model_metrics_all_runs.csv", index=False)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=Path("reports/habitats_eau2027/figures"))
    return p.parse_args()


def main() -> None:
    out = path(parse_args().output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Figure 1 is built separately as an editable draw.io file: make_figure1_drawio.py
    figure_habitats(out)
    figure_overlays(out)
    figure_correspondence(out)
    figure_roc(out)
    figure_deltas(out).to_csv(out / "table3_repeated_cv_deltas.csv", index=False)
    figure_univariate(out).to_csv(out / "table4_univariate_auc.csv", index=False)
    figure_phase8_v1(out)
    tables(out)
    print(sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
