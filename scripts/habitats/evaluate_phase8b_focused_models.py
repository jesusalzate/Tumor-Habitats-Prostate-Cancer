#!/usr/bin/env python3
"""Phase 8b: small prespecified models on registration-clean development cases.

Compares clinical + PI-RADS with and without relative ADC and habitat
composition. Development only; the locked test is never read.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tumor_habitats_mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from .evaluate_phase8_clinical_models import (
        bootstrap_auc,
        bootstrap_indices,
        max_pirads,
        point_metrics,
    )
    from .extract_phase8_whole_lesion_radiomics import select_index_lesions
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from evaluate_phase8_clinical_models import (
        bootstrap_auc,
        bootstrap_indices,
        max_pirads,
        point_metrics,
    )
    from extract_phase8_whole_lesion_radiomics import select_index_lesions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase8b_focused_models_v1.yaml"
)


def relative_adc(
    case_id: str, lesion_id: str, cases_dir: Path, phase5: h5py.File
) -> dict[str, float]:
    """Lesion ADC relative to the rest of the gland, on unnormalized ADC."""
    folder = cases_dir / case_id
    adc = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "adc_common.nii.gz")))
    gland = sitk.GetArrayFromImage(
        sitk.ReadImage(str(folder / "whole_gland_mask_common.nii.gz"))
    ) > 0
    valid = sitk.GetArrayFromImage(
        sitk.ReadImage(str(folder / "multimodal_valid_mask.nii.gz"))
    ) > 0
    index = np.asarray(
        phase5["cases"][case_id]["lesions"][lesion_id]["index_zyx"], dtype=np.int64
    )
    lesion = np.zeros(adc.shape, dtype=bool)
    lesion[index[:, 0], index[:, 1], index[:, 2]] = True
    reference = gland & valid & ~lesion
    require(reference.sum() > 100, f"{case_id}: reference region too small")
    lesion_values = adc[lesion].astype(np.float64)
    reference_median = float(np.median(adc[reference]))
    zonal_path = folder / "zonal_mask_common.nii.gz"
    zone_pz = np.nan
    if zonal_path.exists():
        zones = sitk.GetArrayFromImage(sitk.ReadImage(str(zonal_path)))[lesion]
        zones = zones[zones > 0]  # 1 = peripheral zone, 2 = transition zone
        if zones.size:
            zone_pz = float((zones == 1).mean() >= 0.5)
    return {
        "zone_pz": zone_pz,
        "case_id": case_id,
        "adc_lesion_median": float(np.median(lesion_values)),
        "adc_lesion_p10": float(np.percentile(lesion_values, 10)),
        "adc_reference_median": reference_median,
        "radc_median": float(np.median(lesion_values)) / reference_median,
        "radc_p10": float(np.percentile(lesion_values, 10)) / reference_median,
    }


def build_table(config: dict[str, Any]) -> pd.DataFrame:
    inputs = config["inputs"]
    descriptors = pd.read_csv(resolve_project_path(inputs["phase7_descriptors"]))
    index = select_index_lesions(descriptors)
    exclusions = set(
        pd.read_csv(resolve_project_path(inputs["registration_exclusions"]))["case_id"]
    )
    index = index[~index["case_id"].isin(exclusions)].reset_index(drop=True)

    manifest = pd.read_csv(resolve_project_path(inputs["case_manifest"]))
    table = manifest.merge(index[["case_id", "lesion_id", "lesion_key"]], on="case_id")
    require(set(table["split_role"]) == {"development"}, "Non-development case")

    panel_a = descriptors[descriptors["panel"] == "panel_a"].set_index("lesion_key")
    for column in ("h1_fraction", "h2_fraction", "h3_fraction", "shannon_entropy",
                   "mean_assignment_uncertainty", "lesion_volume_ml", "voxel_count", "h1_volume_ml"):
        table["ha_" + column] = table["lesion_key"].map(panel_a[column])

    marksheet = pd.read_csv(inputs["picai_marksheet"])
    marksheet["study_id"] = marksheet["study_id"].astype(str)
    marksheet["pirads_max"] = marksheet["lesion_PIRADS"].map(max_pirads)
    table["study_id"] = table["study_id"].astype(str)
    table = table.merge(
        marksheet[["study_id", "center", "pirads_max", "case_ISUP"]].rename(
            columns={"case_ISUP": "marksheet_case_ISUP"}
        ),
        on="study_id",
    )
    require(
        np.allclose(table["case_ISUP"], table["marksheet_case_ISUP"]),
        "case_ISUP differs from current picai_labels marksheet",
    )

    cases_dir = resolve_project_path(inputs["phase3_cases_directory"])
    with h5py.File(resolve_project_path(inputs["phase5_container"]), "r") as phase5:
        adc = pd.DataFrame(
            [relative_adc(r.case_id, r.lesion_id, cases_dir, phase5) for r in table.itertuples()]
        )
    table = table.merge(adc, on="case_id")
    table = apply_quality_filters(table, config["cohort"])
    table["log_h1_volume_ml"] = np.log1p(table["ha_h1_volume_ml"] * 10)
    table["log_lesion_volume_ml"] = np.log1p(table["ha_lesion_volume_ml"] * 10)
    table["annotation_pooch25"] = (table["annotation_variant"] == "pooch25").astype(float)
    for name, spec in config["endpoints"].items():
        table[name] = (table["case_ISUP"] >= spec["threshold"]).astype(int)
    return table.sort_values("case_id").reset_index(drop=True)


def apply_quality_filters(table: pd.DataFrame, cohort: dict[str, Any]) -> pd.DataFrame:
    """Optional sensitivity filters, all defined on imaging only (never on ISUP)."""
    variants = cohort.get("annotation_variants")
    if variants:
        table = table[table["annotation_variant"].isin(variants)]
    quality = cohort.get("quality_filter")
    if quality:
        flags = pd.read_csv(resolve_project_path(quality["correspondence_flags"]))
        keep = flags[
            (flags["joint_contrast_at_zero"] >= float(quality["minimum_dwi_contrast"]))
            & ~(flags["consistent_shift"] & bool(quality["exclude_consistent_shift"]))
        ]["case_id"]
        table = table[table["case_id"].isin(keep)
                      & (table["ha_voxel_count"] >= int(quality["minimum_lesion_voxels"]))]
    return table.reset_index(drop=True)


def model_columns(config: dict[str, Any]) -> dict[str, list[str]]:
    groups = config["predictors"]
    always = list(config.get("adjustment_covariates", []))
    return {
        name: always + [column for group in parts for column in groups[group]]
        for name, parts in config["models"].items()
    }


def make_pipeline(config: dict[str, Any]) -> Pipeline:
    spec = config["estimator"]
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=float(spec["C"]), max_iter=5000)),
        ]
    )


def cross_validated(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.full(len(y), np.nan)
    fold_auc = []
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        pipeline = make_pipeline(config).fit(X[train], y[train])
        oof[test] = pipeline.predict_proba(X[test])[:, 1]
        fold_auc.append(roc_auc_score(y[test], oof[test]))
    return oof, np.asarray(fold_auc)


def repeated_folds(y: np.ndarray, groups: np.ndarray, config: dict[str, Any]) -> list[np.ndarray]:
    spec = config["evaluation"]["repeated_cv"]
    result = []
    for repeat in range(int(spec["repeats"])):
        splitter = StratifiedGroupKFold(
            n_splits=int(spec["folds"]),
            shuffle=True,
            random_state=int(spec["seeds_start"]) + repeat,
        )
        folds = np.zeros(len(y), dtype=int)
        for fold, (_, test) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
            folds[test] = fold
        result.append(folds)
    return result


def coefficient_table(
    table: pd.DataFrame, columns: dict[str, list[str]], endpoint: str, config: dict[str, Any]
) -> pd.DataFrame:
    """Standardized coefficients of each model fitted on all clean cases (descriptive)."""
    rows = []
    y = table[endpoint].to_numpy()
    for model, cols in columns.items():
        pipeline = make_pipeline(config).fit(table[cols].to_numpy(dtype=float), y)
        names = cols + [f"missing_{c}" for c, m in zip(cols, table[cols].isna().any()) if m]
        for name, value in zip(names, pipeline["model"].coef_[0]):
            rows.append({"endpoint": endpoint, "model": model, "predictor": name,
                         "standardized_coefficient": float(value)})
    return pd.DataFrame(rows)


def plot_report(table, predictions, metrics, repeats, output_dir: Path) -> None:
    primary = predictions[predictions["endpoint"] == "aggressive_cspca"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    for model in list(dict.fromkeys(primary["model"]))[:7]:
        part = primary[primary["model"] == model]
        row = metrics[(metrics["endpoint"] == "aggressive_cspca") & (metrics["model"] == model)].iloc[0]
        fpr, tpr, _ = roc_curve(part["y_true"], part["probability"])
        ax.plot(fpr, tpr, label=f"{model} {row.auc:.2f} ({row.auc_ci_low:.2f}–{row.auc_ci_high:.2f})")
    ax.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1)
    ax.set_xlabel("1 − especificidad")
    ax.set_ylabel("Sensibilidad")
    ax.set_title(f"ISUP ≥3 vs 2, casos con corregistro limpio (n={table.shape[0]})")
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    part = repeats[repeats["endpoint"] == "aggressive_cspca"]
    contrasts = sorted(part["contrast"].unique())
    data = [part.loc[part["contrast"] == c, "delta_auc"].to_numpy() for c in contrasts]
    ax.boxplot(data, vert=False, tick_labels=[c.replace("_vs_", "\nvs ") for c in contrasts])
    ax.axvline(0, color="0.5", linestyle="--")
    ax.axvline(0.03, color="#D85A30", linestyle=":", label="umbral +0,03")
    ax.set_xlabel("ΔAUC por repetición de CV (20 × 5 folds)")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "focused_models.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    groups = {"ISUP 2": table["case_ISUP"] == 2, "ISUP 3": table["case_ISUP"] == 3,
              "ISUP 4–5": table["case_ISUP"] >= 4}
    for ax, (column, label) in zip(axes, [("ha_h1_fraction", "Fracción H1 (ADC bajo/HBV alto)"),
                                          ("ha_h3_fraction", "Fracción H3 (ADC alto)"),
                                          ("ha_shannon_entropy", "Entropía de hábitats"),
                                          ("radc_median", "ADC relativo (mediana)")]):
        ax.boxplot([table.loc[m, column].dropna() for m in groups.values()],
                   tick_labels=list(groups.keys()))
        ax.set_title(label, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "descriptors_by_isup.png", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = args.output_dir or resolve_project_path(config["storage"]["output_directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    require(args.overwrite or not (output_dir / "model_metrics.csv").exists(),
            "Outputs exist; use --overwrite")
    started = time.time()
    evaluation = config["evaluation"]
    repetitions = args.bootstrap or int(evaluation["bootstrap_repetitions"])
    seed = int(evaluation["random_seed"])

    table = build_table(config)
    table.to_csv(output_dir / "case_table.csv", index=False)
    columns = model_columns(config)
    contrasts = config["primary_contrasts"] + config["secondary_contrasts"]

    metric_rows, prediction_frames, paired_rows, repeat_rows, strata_rows = [], [], [], [], []
    coefficients = []
    groups = table["patient_key"].to_numpy()
    folds = table["cv_fold"].to_numpy()
    for endpoint in config["endpoints"]:
        y = table[endpoint].to_numpy()
        samples = bootstrap_indices(groups, y, repetitions, seed)
        oof, fold_auc = {}, {}
        for model, cols in columns.items():
            X = table[cols].to_numpy(dtype=float)
            oof[model], fold_auc[model] = cross_validated(X, y, folds, config)
            boot = bootstrap_auc(y, oof[model], samples)
            metric_rows.append(
                {"endpoint": endpoint, "model": model, "n_cases": len(y),
                 "n_positive": int(y.sum()), "n_predictors": len(cols)}
                | point_metrics(y, oof[model])
                | {"auc_ci_low": float(np.percentile(boot, 2.5)),
                   "auc_ci_high": float(np.percentile(boot, 97.5)),
                   "mean_fold_auc": float(fold_auc[model].mean())}
            )
            prediction_frames.append(pd.DataFrame(
                {"endpoint": endpoint, "model": model, "case_id": table["case_id"],
                 "y_true": y, "probability": oof[model]}))
            for stratum in evaluation["strata"]:
                for value, part in table.groupby(stratum):
                    yy = y[part.index]
                    if 0 < yy.sum() < len(yy):
                        strata_rows.append(
                            {"endpoint": endpoint, "model": model, "stratum": stratum,
                             "value": value, "n_cases": len(yy), "n_positive": int(yy.sum()),
                             "auc": float(roc_auc_score(yy, oof[model][part.index]))})
        for candidate, reference in contrasts:
            delta = bootstrap_auc(y, oof[candidate], samples) - bootstrap_auc(y, oof[reference], samples)
            paired_rows.append(
                {"endpoint": endpoint, "candidate": candidate, "reference": reference,
                 "delta_auc": float(roc_auc_score(y, oof[candidate]) - roc_auc_score(y, oof[reference])),
                 "delta_ci_low": float(np.percentile(delta, 2.5)),
                 "delta_ci_high": float(np.percentile(delta, 97.5)),
                 "bootstrap_p_two_sided": float(min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean())))})
        for repeat, repeat_folds in enumerate(repeated_folds(y, groups, config)):
            repeat_oof = {
                model: cross_validated(table[cols].to_numpy(dtype=float), y, repeat_folds, config)[0]
                for model, cols in columns.items()
            }
            for candidate, reference in contrasts:
                repeat_rows.append(
                    {"endpoint": endpoint, "repeat": repeat,
                     "contrast": f"{candidate}_vs_{reference}",
                     "candidate_auc": float(roc_auc_score(y, repeat_oof[candidate])),
                     "reference_auc": float(roc_auc_score(y, repeat_oof[reference])),
                     "delta_auc": float(roc_auc_score(y, repeat_oof[candidate])
                                        - roc_auc_score(y, repeat_oof[reference]))})
        coefficients.append(coefficient_table(table, columns, endpoint, config))

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    paired = pd.DataFrame(paired_rows)
    repeats = pd.DataFrame(repeat_rows)
    repeat_summary = (
        repeats.groupby(["endpoint", "contrast"])["delta_auc"]
        .agg(mean_delta="mean", sd_delta="std",
             fraction_positive=lambda d: float((d > 0).mean()))
        .reset_index()
    )
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    predictions.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)
    paired.to_csv(output_dir / "paired_comparisons.csv", index=False)
    repeats.to_csv(output_dir / "repeated_cv_deltas.csv", index=False)
    repeat_summary.to_csv(output_dir / "repeated_cv_summary.csv", index=False)
    pd.DataFrame(strata_rows).to_csv(output_dir / "strata_metrics.csv", index=False)
    pd.concat(coefficients).to_csv(output_dir / "standardized_coefficients.csv", index=False)
    plot_report(table, predictions, metrics, repeats, output_dir)

    primary_endpoint = next(name for name, spec in config["endpoints"].items() if spec["role"] == "primary")
    primary = repeat_summary[repeat_summary["endpoint"] == primary_endpoint].set_index("contrast")

    def passes(contrast: str) -> bool:
        row = primary.loc[contrast]
        return bool(row.mean_delta >= 0.03 and row.fraction_positive >= 0.8)

    habitat_contrasts = [f"{c}_vs_{r}" for c, r in config["primary_contrasts"]]
    radc_contrast = config.get("radc_contrast", "M2_clinical_pirads_radc_vs_M1_clinical_pirads")
    if any(passes(c) for c in habitat_contrasts):
        decision = "habitats_add_value"
    elif radc_contrast in primary.index and passes(radc_contrast):
        decision = "radc_only_value"
    else:
        decision = "no_incremental_value"
    summary = {
        "protocol_id": config["protocol"]["id"],
        "config_sha256": sha256_file(args.config),
        "n_cases": int(len(table)),
        "n_registration_excluded": int(
            len(pd.read_csv(resolve_project_path(config["inputs"]["registration_exclusions"])).query("split_role == 'development'"))
        ),
        "locked_test_processed": bool((table["split_role"] != "development").any()),
        "decision": decision,
        "primary_endpoint": primary_endpoint,
        "primary_repeated_cv": primary.reset_index().to_dict(orient="records"),
        "bootstrap_repetitions": repetitions,
        "runtime_seconds": round(time.time() - started, 1),
        "status": "PASS",
    }
    require(not summary["locked_test_processed"], "Locked test processed")
    (output_dir / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
