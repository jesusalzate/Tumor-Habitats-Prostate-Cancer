#!/usr/bin/env python3
"""Phase 8: cross-validated clinical evaluation of habitat descriptors.

Only development cases are used; the locked test is never read. Outer folds
are the frozen protocol folds; every imputation, scaling and hyperparameter
choice is fitted inside the training fold.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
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
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

try:
    from .build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from .extract_phase8_whole_lesion_radiomics import select_index_lesions
except ImportError:
    from build_phase5_feature_panels import require, resolve_project_path, sha256_file
    from extract_phase8_whole_lesion_radiomics import select_index_lesions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs" / "habitats" / "phase8_clinical_validation_v1.yaml"
)
DESCRIPTOR_ID_COLUMNS = {
    "case_id",
    "cohort_id",
    "patient_key",
    "protocol_role",
    "split_role",
    "cv_fold",
    "annotation_variant",
    "lesion_id",
    "lesion_key",
    "panel",
}
SET_FEATURE_SETS = {
    "panel_b_set": [
        "clinical_only",
        "whole_lesion_radiomics",
        "lesion_intensity_median",
        "panel_a_habitats",
        "panel_b_habitats",
        "clinical_plus_panel_b_habitats",
        "clinical_plus_panel_a_habitats",
        "clinical_plus_whole_lesion_radiomics",
        "clinical_plus_pirads",
        "pirads_plus_panel_b_habitats",
    ],
    "panel_a_set": [
        "clinical_only",
        "whole_lesion_radiomics",
        "lesion_intensity_median",
        "panel_a_habitats",
        "clinical_plus_panel_a_habitats",
        "clinical_plus_whole_lesion_radiomics",
        "clinical_plus_pirads",
    ],
}
ENDPOINT_THRESHOLDS = {"aggressive_cspca": 3, "high_grade_cspca": 4}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def max_pirads(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    scores = [float(t) for t in str(value).split(",") if t.strip().isdigit()]
    return max(scores) if scores else np.nan


def descriptor_columns(frame: pd.DataFrame, exclusions: dict[str, Any]) -> list[str]:
    columns = []
    for column in frame.columns:
        if column in DESCRIPTOR_ID_COLUMNS or column in exclusions["columns"]:
            continue
        if any(column.startswith(p) for p in exclusions["prefixes"]):
            continue
        if pd.api.types.is_numeric_dtype(frame[column]):
            columns.append(column)
    return columns


def index_lesion_intensity_medians(
    phase5_path: Path, index: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    with h5py.File(phase5_path, "r") as container:
        names = json.loads(container.attrs["panel_a_feature_names_json"])
        for row in index.itertuples():
            features = np.asarray(
                container["cases"][row.case_id]["lesions"][row.lesion_id][
                    "panel_a_features"
                ],
                dtype=np.float64,
            )
            medians = np.nanmedian(features, axis=0)
            rows.append(
                {"case_id": row.case_id}
                | {f"li_{n}_median": float(v) for n, v in zip(names, medians)}
            )
    return pd.DataFrame(rows)


def build_case_table(config: dict[str, Any], output_dir: Path) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    inputs = config["inputs"]
    manifest = pd.read_csv(resolve_project_path(inputs["case_manifest"]))
    descriptors = pd.read_csv(resolve_project_path(inputs["phase7_descriptors"]))
    require(
        "locked_test" not in set(descriptors["split_role"]),
        "Locked test descriptors found in phase 7 output",
    )
    index = select_index_lesions(descriptors)
    require(
        len(index) == int(inputs["required_development_cases"]),
        f"Expected {inputs['required_development_cases']} index lesions, got {len(index)}",
    )

    exclusions = config["habitat_descriptor_exclusions"]
    by_panel = {
        panel: descriptors[descriptors["panel"] == panel].set_index("lesion_key")
        for panel in ("panel_a", "panel_b")
    }
    habitat_cols = descriptor_columns(descriptors, exclusions)
    table = manifest[manifest["case_id"].isin(index["case_id"])].copy()
    require(set(table["split_role"]) == {"development"}, "Non-development case")
    table = table.merge(
        index[["case_id", "lesion_id", "lesion_key"]], on="case_id", how="left"
    )
    for panel, prefix in (("panel_a", "ha_"), ("panel_b", "hb_")):
        frame = by_panel[panel].reindex(table["lesion_key"])[habitat_cols]
        frame.columns = [prefix + c for c in habitat_cols]
        table = pd.concat([table.reset_index(drop=True), frame.reset_index(drop=True)], axis=1)
    table["panel_b_index_eligible"] = table["lesion_key"].isin(by_panel["panel_b"].index)

    marksheet = pd.read_csv(inputs["picai_marksheet"])
    marksheet["study_id"] = marksheet["study_id"].astype(str)
    marksheet["pirads_max"] = marksheet["lesion_PIRADS"].map(max_pirads)
    table["study_id"] = table["study_id"].astype(str)
    table = table.merge(
        marksheet[["study_id", "center", "pirads_max", "case_ISUP"]].rename(
            columns={"case_ISUP": "marksheet_case_ISUP"}
        ),
        on="study_id",
        how="left",
    )
    require(
        np.allclose(table["case_ISUP"], table["marksheet_case_ISUP"]),
        "case_ISUP differs between manifest and current picai_labels marksheet",
    )

    radiomics = pd.read_csv(output_dir / config["whole_lesion_radiomics"]["output"])
    table = table.merge(radiomics.drop(columns=["lesion_id"]), on="case_id", how="left")
    intensity = index_lesion_intensity_medians(
        resolve_project_path(inputs["phase5_container"]), index
    )
    table = table.merge(intensity, on="case_id", how="left")

    for endpoint, threshold in ENDPOINT_THRESHOLDS.items():
        table[endpoint] = (table["case_ISUP"] >= threshold).astype(int)

    columns = {
        "clinical_only": list(config["feature_sets"]["clinical_only"]["columns"]),
        "whole_lesion_radiomics": [c for c in table.columns if c.startswith("wl_")],
        "lesion_intensity_median": [c for c in table.columns if c.startswith("li_")],
        "panel_a_habitats": ["ha_" + c for c in habitat_cols],
        "panel_b_habitats": ["hb_" + c for c in habitat_cols],
        "pirads": ["pirads_max"],
    }
    for name, spec in config["feature_sets"].items():
        if "combine" in spec:
            columns[name] = [c for part in spec["combine"] for c in columns[part]]
    return table.sort_values("case_id").reset_index(drop=True), columns


def make_search(algorithm: str, config: dict[str, Any], n_train: int, workers: int):
    models = config["models"]
    seed = int(models["random_seed"])
    if algorithm == "elastic_net":
        spec = models["primary"]
        pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("variance", VarianceThreshold()),
                (
                    "quantile",
                    QuantileTransformer(
                        n_quantiles=min(100, n_train),
                        output_distribution="normal",
                        random_state=seed,
                    ),
                ),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver=spec["solver"],
                        max_iter=int(spec["max_iter"]),
                        random_state=seed,
                    ),
                ),
            ]
        )
        grid = {f"model__{k}": v for k, v in spec["grid"].items()}
    else:
        spec = models["secondary"]
        pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("variance", VarianceThreshold()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=int(spec["n_estimators"]),
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        grid = {f"model__{k}": v for k, v in spec["grid"].items()}
    inner = StratifiedGroupKFold(
        n_splits=int(models["inner_cv"]["folds"]), shuffle=True, random_state=seed
    )
    return GridSearchCV(
        pipeline, grid, scoring="roc_auc", cv=inner, n_jobs=workers, refit=True
    ), inner


def nested_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    groups: np.ndarray,
    algorithm: str,
    config: dict[str, Any],
    workers: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    oof = np.full(len(y), np.nan)
    fold_rows = []
    for fold in sorted(np.unique(folds)):
        train, test = folds != fold, folds == fold
        search, inner = make_search(algorithm, config, int(train.sum()), workers)
        search.fit(X[train], y[train], groups=groups[train])
        oof[test] = search.predict_proba(X[test])[:, 1]
        fold_rows.append(
            {
                "fold": int(fold),
                "n_test": int(test.sum()),
                "positives_test": int(y[test].sum()),
                "auc": float(roc_auc_score(y[test], oof[test])),
                "inner_best_auc": float(search.best_score_),
                "best_params": json.dumps(
                    {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                ),
            }
        )
    return oof, fold_rows


def calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope_model = LogisticRegression(penalty=None, max_iter=1000).fit(logit[:, None], y)
    slope = float(slope_model.coef_[0, 0])
    intercept = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(intercept + logit)))
        step = (y - q).sum() / max((q * (1 - q)).sum(), 1e-12)
        intercept += step
        if abs(step) < 1e-10:
            break
    return float(intercept), slope


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    fpr, tpr, thresholds = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    threshold = float(thresholds[best])
    predicted = p >= threshold
    sensitivity = float(predicted[y == 1].mean())
    specificity = float((~predicted[y == 0]).mean())
    intercept, slope = calibration(y, p)
    return {
        "auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "youden_threshold": threshold,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
    }


def bootstrap_indices(groups: np.ndarray, y: np.ndarray, repetitions: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in unique}
    samples = []
    while len(samples) < repetitions:
        chosen = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([members[g] for g in chosen])
        if 0 < y[index].sum() < len(index):
            samples.append(index)
    return samples


def bootstrap_auc(y: np.ndarray, p: np.ndarray, samples: list[np.ndarray]) -> np.ndarray:
    return np.asarray([roc_auc_score(y[i], p[i]) for i in samples])


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order] * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(n)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def univariate_associations(table: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    spec = config["evaluation"]["univariate_associations"]
    rows = []
    for panel, prefix, subset in (
        ("panel_a", "ha_", table),
        ("panel_b", "hb_", table[table["panel_b_index_eligible"]]),
    ):
        if panel not in spec["panels"]:
            continue
        y = subset["aggressive_cspca"].to_numpy()
        for descriptor in spec["descriptors"]:
            values = subset[prefix + descriptor].to_numpy(dtype=float)
            neg, pos = values[y == 0], values[y == 1]
            neg, pos = neg[np.isfinite(neg)], pos[np.isfinite(pos)]
            statistic, p_value = mannwhitneyu(pos, neg, alternative="two-sided")
            rows.append(
                {
                    "panel": panel,
                    "descriptor": descriptor,
                    "n_isup2": len(neg),
                    "n_isup_ge3": len(pos),
                    "median_isup2": float(np.median(neg)),
                    "median_isup_ge3": float(np.median(pos)),
                    "auc_univariate": float(statistic / (len(pos) * len(neg))),
                    "p_value": float(p_value),
                }
            )
    frame = pd.DataFrame(rows)
    frame["q_value_bh"] = bh_fdr(frame["p_value"].to_numpy())
    frame["significant_fdr_0_05"] = frame["q_value_bh"] < 0.05
    return frame


def plot_report(
    table: pd.DataFrame,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    associations: pd.DataFrame,
    pdf_path: Path,
    png_path: Path,
) -> None:
    primary = predictions[
        (predictions["analysis_set"] == "panel_b_set")
        & (predictions["endpoint"] == "aggressive_cspca")
        & (predictions["algorithm"] == "elastic_net")
    ]
    shown = [
        "clinical_only",
        "whole_lesion_radiomics",
        "panel_a_habitats",
        "panel_b_habitats",
        "clinical_plus_panel_b_habitats",
        "clinical_plus_pirads",
    ]
    metric_index = metrics.set_index(["analysis_set", "endpoint", "algorithm", "feature_set"])
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for feature_set in shown:
            part = primary[primary["feature_set"] == feature_set]
            fpr, tpr, _ = roc_curve(part["y_true"], part["probability"])
            row = metric_index.loc[("panel_b_set", "aggressive_cspca", "elastic_net", feature_set)]
            ax.plot(
                fpr,
                tpr,
                label=f"{feature_set} AUC {row.auc:.2f} ({row.auc_ci_low:.2f}–{row.auc_ci_high:.2f})",
            )
        ax.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1)
        ax.set_xlabel("1 − especificidad")
        ax.set_ylabel("Sensibilidad")
        ax.set_title(
            f"ISUP ≥3 vs ISUP 2 — CV 5 folds, desarrollo (n={primary['case_id'].nunique()})"
        )
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(png_path, dpi=300)
        pdf.savefig(fig)
        plt.close(fig)

        for analysis_set in ("panel_b_set", "panel_a_set"):
            part = metrics[
                (metrics["analysis_set"] == analysis_set)
                & (metrics["endpoint"] == "aggressive_cspca")
            ].sort_values(["algorithm", "auc"])
            fig, ax = plt.subplots(figsize=(8, 0.35 * len(part) + 1.5))
            labels = part["algorithm"] + " · " + part["feature_set"]
            ax.errorbar(
                part["auc"],
                np.arange(len(part)),
                xerr=[part["auc"] - part["auc_ci_low"], part["auc_ci_high"] - part["auc"]],
                fmt="o",
            )
            ax.set_yticks(np.arange(len(part)), labels, fontsize=7)
            ax.axvline(0.5, color="0.7", linestyle="--")
            ax.set_xlabel("ROC AUC (IC95% bootstrap por paciente)")
            ax.set_title(f"{analysis_set}: ISUP ≥3")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for row_index, (panel, prefix, subset) in enumerate(
            (
                ("Panel A", "ha_", table),
                ("Panel B", "hb_", table[table["panel_b_index_eligible"]]),
            )
        ):
            for habitat in range(3):
                ax = axes[row_index, habitat]
                column = f"{prefix}h{habitat + 1}_fraction"
                data = [
                    subset.loc[subset["aggressive_cspca"] == v, column].dropna()
                    for v in (0, 1)
                ]
                ax.boxplot(data, tick_labels=["ISUP 2", "ISUP ≥3"])
                ax.set_title(f"{panel} H{habitat + 1}", fontsize=9)
                ax.set_ylabel("Fracción de la lesión", fontsize=8)
        fig.suptitle("Fracción de hábitat en la lesión índice")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(associations) + 1.5))
        ax.axis("off")
        shown_table = associations[
            ["panel", "descriptor", "median_isup2", "median_isup_ge3", "auc_univariate", "q_value_bh"]
        ].round(3)
        ax.table(cellText=shown_table.values, colLabels=shown_table.columns, loc="center", fontsize=7)
        ax.set_title("Asociaciones univariantes (Mann–Whitney, FDR BH)")
        pdf.savefig(fig)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-random-forest", action="store_true")
    parser.add_argument("--bootstrap", type=int)
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    args = parse_args()
    config = load_config(args.config)
    storage = config["storage"]
    output_dir = args.output_dir or resolve_project_path(storage["output_directory"])
    metrics_path = output_dir / storage["metrics"]
    require(
        args.overwrite or not metrics_path.exists(),
        f"{metrics_path} exists; use --overwrite to replace it",
    )
    workers = args.workers or int(config["execution"]["workers"])
    repetitions = args.bootstrap or int(
        config["evaluation"]["confidence_intervals"]["repetitions"]
    )
    seed = int(config["models"]["random_seed"])
    started = time.time()

    table, columns = build_case_table(config, output_dir)
    table.to_csv(output_dir / storage["case_table"], index=False)

    algorithms = ["elastic_net"] + ([] if args.skip_random_forest else ["random_forest"])
    prediction_frames, metric_rows, fold_rows, paired_rows, strata_rows = [], [], [], [], []
    for analysis_set, feature_sets in SET_FEATURE_SETS.items():
        subset = (
            table[table["panel_b_index_eligible"]]
            if analysis_set == "panel_b_set"
            else table
        ).reset_index(drop=True)
        folds = subset["cv_fold"].to_numpy()
        groups = subset["patient_key"].to_numpy()
        for endpoint in ENDPOINT_THRESHOLDS:
            y = subset[endpoint].to_numpy()
            samples = bootstrap_indices(groups, y, repetitions, seed)
            for algorithm in algorithms:
                oof_by_set: dict[str, np.ndarray] = {}
                fold_auc_by_set: dict[str, np.ndarray] = {}
                for feature_set in feature_sets:
                    X = subset[columns[feature_set]].astype(float)
                    X = X.loc[:, X.notna().any()]
                    oof, folds_info = nested_cv(
                        X.to_numpy(), y, folds, groups, algorithm, config, workers
                    )
                    oof_by_set[feature_set] = oof
                    fold_auc_by_set[feature_set] = np.asarray([f["auc"] for f in folds_info])
                    for f in folds_info:
                        fold_rows.append(
                            {
                                "analysis_set": analysis_set,
                                "endpoint": endpoint,
                                "algorithm": algorithm,
                                "feature_set": feature_set,
                            }
                            | f
                        )
                    boot = bootstrap_auc(y, oof, samples)
                    metric_rows.append(
                        {
                            "analysis_set": analysis_set,
                            "endpoint": endpoint,
                            "algorithm": algorithm,
                            "feature_set": feature_set,
                            "role": config["feature_sets"][feature_set]["role"],
                            "n_cases": len(y),
                            "n_positive": int(y.sum()),
                            "n_features_input": X.shape[1],
                        }
                        | point_metrics(y, oof)
                        | {
                            "auc_ci_low": float(np.percentile(boot, 2.5)),
                            "auc_ci_high": float(np.percentile(boot, 97.5)),
                            "mean_fold_auc": float(fold_auc_by_set[feature_set].mean()),
                            "sd_fold_auc": float(fold_auc_by_set[feature_set].std(ddof=1)),
                        }
                    )
                    prediction_frames.append(
                        pd.DataFrame(
                            {
                                "analysis_set": analysis_set,
                                "endpoint": endpoint,
                                "algorithm": algorithm,
                                "feature_set": feature_set,
                                "case_id": subset["case_id"],
                                "cv_fold": folds,
                                "y_true": y,
                                "probability": oof,
                            }
                        )
                    )
                    for stratum in config["evaluation"]["strata"]:
                        for value, part in subset.groupby(stratum):
                            yy = part[endpoint].to_numpy()
                            if 0 < yy.sum() < len(yy):
                                strata_rows.append(
                                    {
                                        "analysis_set": analysis_set,
                                        "endpoint": endpoint,
                                        "algorithm": algorithm,
                                        "feature_set": feature_set,
                                        "stratum": stratum,
                                        "value": value,
                                        "n_cases": len(yy),
                                        "n_positive": int(yy.sum()),
                                        "auc": float(roc_auc_score(yy, oof[part.index])),
                                    }
                                )
                    print(
                        f"[{time.time() - started:6.0f} s] {analysis_set} {endpoint} "
                        f"{algorithm} {feature_set}: AUC {roc_auc_score(y, oof):.3f}",
                        flush=True,
                    )
                for reference in config["evaluation"]["paired_references"]:
                    ref_boot = bootstrap_auc(y, oof_by_set[reference], samples)
                    for feature_set in feature_sets:
                        if feature_set == reference:
                            continue
                        cand_boot = bootstrap_auc(y, oof_by_set[feature_set], samples)
                        delta = cand_boot - ref_boot
                        paired_rows.append(
                            {
                                "analysis_set": analysis_set,
                                "endpoint": endpoint,
                                "algorithm": algorithm,
                                "candidate": feature_set,
                                "reference": reference,
                                "delta_auc": float(
                                    roc_auc_score(y, oof_by_set[feature_set])
                                    - roc_auc_score(y, oof_by_set[reference])
                                ),
                                "delta_ci_low": float(np.percentile(delta, 2.5)),
                                "delta_ci_high": float(np.percentile(delta, 97.5)),
                                "bootstrap_p_two_sided": float(
                                    min(1.0, 2 * min((delta <= 0).mean(), (delta >= 0).mean()))
                                ),
                                "delta_mean_fold_auc": float(
                                    (fold_auc_by_set[feature_set] - fold_auc_by_set[reference]).mean()
                                ),
                            }
                        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    paired = pd.DataFrame(paired_rows)
    associations = univariate_associations(table, config)
    predictions.to_csv(output_dir / storage["predictions"], index=False)
    metrics.to_csv(metrics_path, index=False)
    pd.DataFrame(fold_rows).to_csv(output_dir / storage["fold_metrics"], index=False)
    paired.to_csv(output_dir / storage["paired_comparisons"], index=False)
    pd.DataFrame(strata_rows).to_csv(output_dir / storage["strata_metrics"], index=False)
    associations.to_csv(output_dir / storage["associations"], index=False)
    plot_report(
        table,
        predictions,
        metrics,
        associations,
        output_dir / storage["report"],
        output_dir / storage["figure_png"],
    )

    primary = config["evaluation"]["primary_comparison"]
    gate_row = paired[
        (paired["analysis_set"] == "panel_b_set")
        & (paired["endpoint"] == "aggressive_cspca")
        & (paired["algorithm"] == "elastic_net")
        & (paired["candidate"] == primary["candidate"])
        & (paired["reference"] == primary["reference"])
    ].iloc[0]
    gate = float(config["evaluation"]["development_gate_mean_fold_auc_improvement"])
    summary = {
        "protocol_id": config["protocol"]["id"],
        "config_sha256": sha256_file(args.config),
        "phase7_descriptors_sha256": sha256_file(
            resolve_project_path(config["inputs"]["phase7_descriptors"])
        ),
        "marksheet_sha256": sha256_file(Path(config["inputs"]["picai_marksheet"])),
        "locked_test_processed": bool(
            (table["split_role"] != "development").any()
        ),
        "n_development_cases": int(len(table)),
        "n_panel_b_set": int(table["panel_b_index_eligible"].sum()),
        "primary_comparison": {
            "candidate": primary["candidate"],
            "reference": primary["reference"],
            "delta_pooled_auc": float(gate_row["delta_auc"]),
            "delta_ci95": [float(gate_row["delta_ci_low"]), float(gate_row["delta_ci_high"])],
            "delta_mean_fold_auc": float(gate_row["delta_mean_fold_auc"]),
            "development_gate_minimum": gate,
            "development_gate_passed": bool(gate_row["delta_mean_fold_auc"] >= gate),
        },
        "bootstrap_repetitions": repetitions,
        "algorithms": algorithms,
        "runtime_seconds": round(time.time() - started, 1),
        "status": "PASS",
    }
    require(not summary["locked_test_processed"], "Locked test processed")
    (output_dir / storage["summary"]).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
