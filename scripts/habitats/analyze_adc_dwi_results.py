#!/usr/bin/env python3
"""
Genera un informe visual e interpretable para el clustering ADC-DWI.

Lee:
- voxel_dataset_adc_dwi_10.csv
- metrics.json
- voxel_cluster_assignments.csv
- patient_cluster_counts.csv
- modelos *.joblib
- muestras PCA generadas por kmeans_adc_dwi.py

Produce:
- INFORME_INTERPRETACION.md
- resumen_dataset.json
- tablas CSV de métricas, acuerdo y características importantes
- gráficas PNG del dataset, clusters, PCA, centroides y selección de k
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("interpret_adc_dwi_results")

MODALITIES = ("ADC", "DWI")
EXPERIMENTS = {
    "habitats_adc": "ADC",
    "habitats_dwi": "DWI",
    "habitats_adc_dwi_joint": "ADC + DWI",
}
ASSIGNMENT_COLUMNS = {
    "cluster_adc": "ADC",
    "cluster_dwi": "DWI",
    "cluster_adc_dwi_joint": "ADC + DWI",
}
FEATURE_CLASSES = (
    "firstorder",
    "glcm",
    "glrlm",
    "glszm",
    "gldm",
    "ngtdm",
    "shape",
    "shape2D",
)
EXCLUDED_SUFFIXES = {
    "x",
    "y",
    "z",
    "i",
    "j",
    "k",
    "row",
    "column",
    "slice",
    "index",
    "voxel_id",
    "voxel_index",
    "point_id",
    "label",
    "mask",
}


def parse_args() -> argparse.Namespace:
    # Rutas reales de este proyecto:
    # - el analizador vive en Tumor-Habitats-Prostate-Cancer/scripts/habitats
    # - el dataset y K-Means fueron generados en Radiomics-Prostate-Cancer
    default_dataset = Path(
        "/home/jaalzate/Projects/Radiomics-Prostate-Cancer/"
        "train/radiomics/clustering_voxels_lesions/"
        "artifacts/test_10_patients_adc_dwi/"
        "voxel_dataset_adc_dwi_10.csv"
    )
    default_kmeans_dir = Path(
        "/home/jaalzate/Projects/Radiomics-Prostate-Cancer/"
        "train/radiomics/clustering_voxels_lesions/"
        "artifacts/test_10_patients_adc_dwi/kmeans_habitats"
    )
    default_output_dir = Path(
        "/home/jaalzate/Projects/Tumor-Habitats-Prostate-Cancer/"
        "scripts/habitats/visual_report"
    )

    parser = argparse.ArgumentParser(
        description="Interpreta y visualiza los resultados ADC-DWI."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_dataset,
    )
    parser.add_argument(
        "--kmeans-dir",
        type=Path,
        default=default_kmeans_dir,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
    )
    parser.add_argument(
        "--expected-patients",
        type=int,
        default=10,
        help="Cantidad de pacientes que debería contener el experimento.",
    )
    parser.add_argument(
        "--max-analysis-rows",
        type=int,
        default=20_000,
        help="Muestra máxima, balanceada por paciente, para evaluar k=2..6.",
    )
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument(
        "--metric-sample-size",
        type=int,
        default=5_000,
        help="Máximo de filas para calcular Silhouette.",
    )
    parser.add_argument("--top-features", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--skip-k-sweep",
        action="store_true",
        help="Omite la evaluación adicional de k=2..k-max.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_inputs(args: argparse.Namespace) -> None:
    if not args.dataset.is_file():
        raise FileNotFoundError(f"No existe el dataset: {args.dataset}")
    if not args.kmeans_dir.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio de K-Means: {args.kmeans_dir}"
        )
    if args.k_min < 2 or args.k_max < args.k_min:
        raise ValueError("El rango de k no es válido.")
    if args.max_analysis_rows < args.k_max:
        raise ValueError("--max-analysis-rows debe ser mayor que k máximo.")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_figure(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def modality_feature_columns(
    columns: Sequence[str],
    modality: str,
) -> list[str]:
    prefix = f"{modality}_"
    selected: list[str] = []

    for column in columns:
        text = str(column)
        if not text.startswith(prefix):
            continue

        suffix = text[len(prefix):].strip()
        normalized = suffix.lower()

        if normalized.startswith("diagnostics_"):
            continue
        if normalized.startswith("unnamed:"):
            continue
        if normalized in EXCLUDED_SUFFIXES:
            continue

        selected.append(text)

    return selected


def parse_feature_name(column: str) -> dict[str, str]:
    modality = "UNKNOWN"
    remainder = column

    for candidate in MODALITIES:
        prefix = f"{candidate}_"
        if column.startswith(prefix):
            modality = candidate
            remainder = column[len(prefix):]
            break

    tokens = remainder.split("_")
    class_index = None
    feature_class = "other"

    for index, token in enumerate(tokens):
        if token.lower() in {item.lower() for item in FEATURE_CLASSES}:
            class_index = index
            feature_class = token
            break

    if class_index is None:
        image_type = "_".join(tokens[:-1]) if len(tokens) > 1 else "unknown"
        feature_name = tokens[-1]
    else:
        image_type = "_".join(tokens[:class_index]) or "original"
        feature_name = "_".join(tokens[class_index + 1:]) or "unknown"

    return {
        "column": column,
        "modality": modality,
        "image_type": image_type,
        "feature_class": feature_class,
        "feature_name": feature_name,
    }


def numeric_frame(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    numeric = frame.loc[:, list(columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    return numeric.replace([np.inf, -np.inf], np.nan)


def balanced_sample(
    dataset: pd.DataFrame,
    max_rows: int,
    random_state: int,
) -> pd.DataFrame:
    if len(dataset) <= max_rows:
        return dataset.copy().reset_index(drop=True)

    patients = dataset["patient_id"].astype(str).unique()
    quota = max(1, math.ceil(max_rows / len(patients)))

    sampled = []
    for offset, (_, group) in enumerate(
        dataset.groupby("patient_id", sort=False)
    ):
        sampled.append(
            group.sample(
                n=min(quota, len(group)),
                random_state=random_state + offset,
            )
        )

    result = pd.concat(sampled, ignore_index=True)
    if len(result) > max_rows:
        result = result.sample(
            n=max_rows,
            random_state=random_state,
        )

    return result.reset_index(drop=True)


def usable_columns(
    sample: pd.DataFrame,
    candidates: Sequence[str],
) -> tuple[list[str], dict[str, str]]:
    numeric = numeric_frame(sample, candidates)
    selected: list[str] = []
    excluded: dict[str, str] = {}

    for column in numeric.columns:
        valid = numeric[column].dropna()
        if valid.empty:
            excluded[column] = "all_missing"
        elif valid.nunique() <= 1:
            excluded[column] = "constant"
        else:
            selected.append(column)

    return selected, excluded


def plot_voxels_per_patient(
    counts: pd.Series,
    output_dir: Path,
) -> None:
    plt.figure(figsize=(10, 6))
    counts.sort_values(ascending=False).plot(kind="bar")
    plt.title("Cantidad de vóxeles por paciente")
    plt.xlabel("Paciente")
    plt.ylabel("Vóxeles")
    plt.xticks(rotation=45, ha="right")
    save_figure(output_dir / "01_voxeles_por_paciente.png")


def plot_missingness(
    missing_table: pd.DataFrame,
    output_dir: Path,
    top_n: int,
) -> None:
    positive = missing_table[missing_table["missing_count"] > 0].head(top_n)
    if positive.empty:
        return

    plt.figure(figsize=(11, 7))
    plt.barh(
        positive["feature"].iloc[::-1],
        positive["missing_fraction"].iloc[::-1],
    )
    plt.title(f"Top {len(positive)} características con datos faltantes")
    plt.xlabel("Fracción de valores faltantes")
    plt.ylabel("Característica")
    save_figure(output_dir / "02_missingness_top_features.png")


def plot_feature_class_counts(
    feature_catalog: pd.DataFrame,
    output_dir: Path,
) -> None:
    for modality in MODALITIES:
        subset = feature_catalog[
            feature_catalog["modality"] == modality
        ]
        counts = subset["feature_class"].value_counts().sort_values()

        plt.figure(figsize=(9, 6))
        counts.plot(kind="barh")
        plt.title(f"Cantidad de características por familia: {modality}")
        plt.xlabel("Número de columnas")
        plt.ylabel("Familia radiómica")
        save_figure(
            output_dir
            / f"03_feature_classes_{modality.lower()}.png"
        )


def summarize_dataset(
    dataset: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path,
    expected_patients: int,
    top_features: int,
) -> dict[str, Any]:
    patient_counts = (
        dataset.groupby("patient_id")
        .size()
        .sort_values(ascending=False)
        .rename("voxel_count")
    )
    patient_counts.to_csv(output_dir / "voxeles_por_paciente.csv")

    numeric = numeric_frame(dataset, feature_columns)
    missing_count = numeric.isna().sum()
    missing_table = pd.DataFrame(
        {
            "feature": missing_count.index,
            "missing_count": missing_count.values,
            "missing_fraction": missing_count.values / len(dataset),
        }
    ).sort_values(
        ["missing_fraction", "feature"],
        ascending=[False, True],
    )
    missing_table.to_csv(
        output_dir / "missingness_por_caracteristica.csv",
        index=False,
    )

    constant_columns = [
        column
        for column in numeric.columns
        if numeric[column].dropna().nunique() <= 1
    ]

    feature_catalog = pd.DataFrame(
        [parse_feature_name(column) for column in feature_columns]
    )
    feature_catalog.to_csv(
        output_dir / "catalogo_caracteristicas.csv",
        index=False,
    )

    feature_class_counts = (
        feature_catalog.groupby(["modality", "feature_class"])
        .size()
        .rename("feature_count")
        .reset_index()
    )
    feature_class_counts.to_csv(
        output_dir / "conteo_familias_radiomicas.csv",
        index=False,
    )

    image_type_counts = (
        feature_catalog.groupby(["modality", "image_type"])
        .size()
        .rename("feature_count")
        .reset_index()
        .sort_values(
            ["modality", "feature_count"],
            ascending=[True, False],
        )
    )
    image_type_counts.to_csv(
        output_dir / "conteo_filtros_imagen.csv",
        index=False,
    )

    plot_voxels_per_patient(patient_counts, output_dir)
    plot_missingness(missing_table, output_dir, top_features)
    plot_feature_class_counts(feature_catalog, output_dir)

    summary: dict[str, Any] = {
        "rows_voxels": int(len(dataset)),
        "columns_total": int(dataset.shape[1]),
        "patients": int(dataset["patient_id"].nunique()),
        "expected_patients": int(expected_patients),
        "complete_expected_cohort": bool(
            dataset["patient_id"].nunique() == expected_patients
        ),
        "adc_features": int(
            (feature_catalog["modality"] == "ADC").sum()
        ),
        "dwi_features": int(
            (feature_catalog["modality"] == "DWI").sum()
        ),
        "features_total": int(len(feature_columns)),
        "missing_cells": int(numeric.isna().sum().sum()),
        "missing_fraction_global": float(
            numeric.isna().sum().sum() / numeric.size
        ),
        "constant_features": int(len(constant_columns)),
        "constant_feature_names": constant_columns,
        "voxels_per_patient": {
            str(patient): int(count)
            for patient, count in patient_counts.items()
        },
    }
    write_json(output_dir / "resumen_dataset.json", summary)
    return summary


def flatten_metrics(metrics_payload: dict[str, Any]) -> pd.DataFrame:
    rows = []

    for experiment, values in metrics_payload.get(
        "experiments",
        {},
    ).items():
        row = {
            "experiment": experiment,
            "display_name": EXPERIMENTS.get(experiment, experiment),
        }
        for key in (
            "rows",
            "features",
            "clusters_found",
            "silhouette",
            "calinski_harabasz",
            "davies_bouldin",
            "inertia",
        ):
            row[key] = values.get(key)

        pca = values.get("pca", {})
        row["pc1_explained_variance_ratio"] = pca.get(
            "pc1_explained_variance_ratio"
        )
        row["pc2_explained_variance_ratio"] = pca.get(
            "pc2_explained_variance_ratio"
        )

        cluster_counts = values.get("cluster_counts", {})
        row["cluster_counts"] = json.dumps(cluster_counts)
        rows.append(row)

    return pd.DataFrame(rows)


def plot_metric_comparison(
    metrics_table: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    valid = metrics_table.dropna(subset=[metric])
    if valid.empty:
        return

    plt.figure(figsize=(9, 6))
    plt.bar(valid["display_name"], valid[metric].astype(float))
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Experimento")
    plt.xticks(rotation=20, ha="right")
    save_figure(output_path)


def analyze_metrics(
    kmeans_dir: Path,
    output_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame]:
    metrics_path = kmeans_dir / "metrics.json"
    if not metrics_path.is_file():
        LOGGER.warning("No existe %s", metrics_path)
        return {}, pd.DataFrame()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    table = flatten_metrics(payload)
    table.to_csv(output_dir / "metricas_kmeans.csv", index=False)

    plot_metric_comparison(
        table,
        "silhouette",
        "Silhouette por experimento",
        "Silhouette (más alto es mejor)",
        output_dir / "04_metric_silhouette.png",
    )
    plot_metric_comparison(
        table,
        "calinski_harabasz",
        "Calinski-Harabasz por experimento",
        "Calinski-Harabasz (más alto es mejor)",
        output_dir / "05_metric_calinski_harabasz.png",
    )
    plot_metric_comparison(
        table,
        "davies_bouldin",
        "Davies-Bouldin por experimento",
        "Davies-Bouldin (más bajo es mejor)",
        output_dir / "06_metric_davies_bouldin.png",
    )
    return payload, table


def plot_cluster_fractions(
    patient_counts: pd.DataFrame,
    output_dir: Path,
) -> None:
    for experiment in patient_counts["experiment"].unique():
        subset = patient_counts[
            patient_counts["experiment"] == experiment
        ].copy()

        overall = (
            subset.groupby("cluster")["voxel_count"]
            .sum()
            .sort_index()
        )
        fractions = overall / overall.sum()
        fractions.to_csv(
            output_dir / f"fraccion_global_{experiment}.csv",
            header=["voxel_fraction"],
        )

        plt.figure(figsize=(8, 6))
        fractions.plot(kind="bar")
        plt.title(f"Fracción global de vóxeles por cluster: {experiment}")
        plt.xlabel("Cluster")
        plt.ylabel("Fracción de vóxeles")
        plt.xticks(rotation=0)
        save_figure(
            output_dir / f"07_cluster_fraction_{experiment}.png"
        )

        pivot = subset.pivot_table(
            index="patient_id",
            columns="cluster",
            values="voxel_fraction",
            fill_value=0,
        ).sort_index()
        pivot.to_csv(
            output_dir / f"fracciones_paciente_{experiment}.csv"
        )

        plt.figure(
            figsize=(
                max(8, 1.1 * len(pivot.columns)),
                max(6, 0.5 * len(pivot.index)),
            )
        )
        image = plt.imshow(
            pivot.to_numpy(),
            aspect="auto",
            interpolation="nearest",
        )
        plt.colorbar(image, label="Fracción de vóxeles")
        plt.title(f"Composición de clusters por paciente: {experiment}")
        plt.xlabel("Cluster")
        plt.ylabel("Paciente")
        plt.xticks(
            range(len(pivot.columns)),
            [str(value) for value in pivot.columns],
        )
        plt.yticks(
            range(len(pivot.index)),
            [str(value) for value in pivot.index],
        )
        save_figure(
            output_dir / f"08_patient_heatmap_{experiment}.png"
        )


def plot_contingency(
    table: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(7, 6))
    image = plt.imshow(
        table.to_numpy(),
        aspect="auto",
        interpolation="nearest",
    )
    plt.colorbar(image, label="Proporción por fila")
    plt.title(title)
    plt.xlabel("Cluster B")
    plt.ylabel("Cluster A")
    plt.xticks(
        range(len(table.columns)),
        [str(value) for value in table.columns],
    )
    plt.yticks(
        range(len(table.index)),
        [str(value) for value in table.index],
    )
    save_figure(output_path)


def analyze_assignments(
    kmeans_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assignments_path = kmeans_dir / "voxel_cluster_assignments.csv"
    counts_path = kmeans_dir / "patient_cluster_counts.csv"

    assignments = (
        pd.read_csv(assignments_path, dtype={"patient_id": str})
        if assignments_path.is_file()
        else pd.DataFrame()
    )
    patient_counts = (
        pd.read_csv(counts_path, dtype={"patient_id": str})
        if counts_path.is_file()
        else pd.DataFrame()
    )

    if not patient_counts.empty:
        plot_cluster_fractions(patient_counts, output_dir)

    agreement_rows = []
    if not assignments.empty:
        pairs = (
            ("cluster_adc", "cluster_dwi"),
            ("cluster_adc", "cluster_adc_dwi_joint"),
            ("cluster_dwi", "cluster_adc_dwi_joint"),
        )

        for left, right in pairs:
            if left not in assignments or right not in assignments:
                continue

            left_values = assignments[left]
            right_values = assignments[right]

            ari = adjusted_rand_score(left_values, right_values)
            nmi = normalized_mutual_info_score(
                left_values,
                right_values,
            )
            agreement_rows.append(
                {
                    "clustering_a": ASSIGNMENT_COLUMNS[left],
                    "clustering_b": ASSIGNMENT_COLUMNS[right],
                    "adjusted_rand_index": float(ari),
                    "normalized_mutual_information": float(nmi),
                }
            )

            contingency = pd.crosstab(
                left_values,
                right_values,
                normalize="index",
            )
            safe_name = (
                f"{left.removeprefix('cluster_')}"
                f"_vs_{right.removeprefix('cluster_')}"
            )
            contingency.to_csv(
                output_dir / f"contingencia_{safe_name}.csv"
            )
            plot_contingency(
                contingency,
                title=(
                    f"Correspondencia de clusters: "
                    f"{ASSIGNMENT_COLUMNS[left]} vs "
                    f"{ASSIGNMENT_COLUMNS[right]}"
                ),
                output_path=output_dir
                / f"09_contingency_{safe_name}.png",
            )

    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(
        output_dir / "acuerdo_entre_clusterings.csv",
        index=False,
    )
    return assignments, agreement


def analyze_models(
    kmeans_dir: Path,
    output_dir: Path,
    top_n: int,
) -> dict[str, list[str]]:
    top_features_by_experiment: dict[str, list[str]] = {}

    for experiment, display_name in EXPERIMENTS.items():
        model_path = kmeans_dir / f"{experiment}_model.joblib"
        if not model_path.is_file():
            LOGGER.warning("No existe %s", model_path)
            continue

        payload = joblib.load(model_path)
        columns = list(payload["columns"])
        weights = np.asarray(
            payload.get(
                "feature_weights",
                np.ones(len(columns), dtype=float),
            ),
            dtype=float,
        )
        weighted_centers = np.asarray(
            payload["model"].cluster_centers_,
            dtype=float,
        )
        scaled_centers = weighted_centers / weights

        separation = np.ptp(scaled_centers, axis=0)
        order = np.argsort(separation)[::-1][:top_n]

        top_table = pd.DataFrame(
            {
                "feature": [columns[index] for index in order],
                "standardized_centroid_range": separation[order],
            }
        )
        for cluster in range(scaled_centers.shape[0]):
            top_table[f"cluster_{cluster}_z"] = scaled_centers[
                cluster,
                order,
            ]

        top_table.to_csv(
            output_dir / f"top_features_{experiment}.csv",
            index=False,
        )
        top_features_by_experiment[experiment] = list(
            top_table["feature"]
        )

        plt.figure(figsize=(11, 8))
        plt.barh(
            top_table["feature"].iloc[::-1],
            top_table["standardized_centroid_range"].iloc[::-1],
        )
        plt.title(
            f"Características que más separan centroides: {display_name}"
        )
        plt.xlabel(
            "Rango entre centroides en unidades estandarizadas"
        )
        plt.ylabel("Característica")
        save_figure(
            output_dir / f"10_top_features_{experiment}.png"
        )

        profile_count = min(10, len(top_table))
        profile = top_table.iloc[:profile_count]
        x = np.arange(profile_count)

        plt.figure(figsize=(12, 7))
        for cluster in range(scaled_centers.shape[0]):
            plt.plot(
                x,
                profile[f"cluster_{cluster}_z"],
                marker="o",
                label=f"Cluster {cluster}",
            )
        plt.axhline(0, linewidth=1)
        plt.title(
            f"Perfil estandarizado de centroides: {display_name}"
        )
        plt.xlabel("Característica")
        plt.ylabel("Centroide estandarizado (z)")
        plt.xticks(
            x,
            profile["feature"],
            rotation=65,
            ha="right",
        )
        plt.legend()
        save_figure(
            output_dir / f"11_centroid_profile_{experiment}.png"
        )

    return top_features_by_experiment


def plot_existing_pca(
    kmeans_dir: Path,
    output_dir: Path,
    metrics_payload: dict[str, Any],
) -> None:
    for experiment, display_name in EXPERIMENTS.items():
        pca_path = kmeans_dir / f"{experiment}_pca_sample.csv"
        if not pca_path.is_file():
            continue

        frame = pd.read_csv(pca_path)
        if not {"pc1", "pc2", "cluster"}.issubset(frame.columns):
            continue

        pca_metrics = (
            metrics_payload.get("experiments", {})
            .get(experiment, {})
            .get("pca", {})
        )
        pc1 = pca_metrics.get("pc1_explained_variance_ratio")
        pc2 = pca_metrics.get("pc2_explained_variance_ratio")

        xlabel = (
            f"PC1 ({100 * pc1:.1f}% var.)"
            if pc1 is not None
            else "PC1"
        )
        ylabel = (
            f"PC2 ({100 * pc2:.1f}% var.)"
            if pc2 is not None
            else "PC2"
        )

        plt.figure(figsize=(9, 7))
        for cluster in sorted(frame["cluster"].unique()):
            subset = frame[frame["cluster"] == cluster]
            plt.scatter(
                subset["pc1"],
                subset["pc2"],
                s=8,
                alpha=0.35,
                label=f"Cluster {cluster}",
            )
        plt.title(f"PCA de clusters: {display_name}")
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
        save_figure(
            output_dir / f"12_pca_{experiment}.png"
        )


def prepare_experiment_matrix(
    sample: pd.DataFrame,
    columns: Sequence[str],
    equal_modality_weighting: bool,
) -> tuple[np.ndarray, list[str]]:
    selected, _ = usable_columns(sample, columns)
    if not selected:
        raise RuntimeError("No quedan características utilizables.")

    raw = numeric_frame(sample, selected)
    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(raw)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)

    if not equal_modality_weighting:
        return scaled, selected

    adc_count = sum(column.startswith("ADC_") for column in selected)
    dwi_count = sum(column.startswith("DWI_") for column in selected)
    if adc_count == 0 or dwi_count == 0:
        raise RuntimeError(
            "El experimento conjunto no contiene ambas modalidades."
        )

    weights = np.ones(len(selected), dtype=float)
    for index, column in enumerate(selected):
        if column.startswith("ADC_"):
            weights[index] = 1.0 / math.sqrt(adc_count)
        elif column.startswith("DWI_"):
            weights[index] = 1.0 / math.sqrt(dwi_count)

    return scaled * weights, selected


def evaluate_k_range(
    dataset: pd.DataFrame,
    adc_columns: list[str],
    dwi_columns: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    sample = balanced_sample(
        dataset,
        max_rows=args.max_analysis_rows,
        random_state=args.random_state,
    )

    experiment_configs = {
        "ADC": (adc_columns, False),
        "DWI": (dwi_columns, False),
        "ADC + DWI": (adc_columns + dwi_columns, True),
    }

    rows = []
    for offset, (name, (columns, equal_weight)) in enumerate(
        experiment_configs.items()
    ):
        LOGGER.info("Evaluando k para %s.", name)
        matrix, selected = prepare_experiment_matrix(
            sample,
            columns,
            equal_modality_weighting=equal_weight,
        )

        rng = np.random.default_rng(args.random_state + offset)
        if len(matrix) > args.metric_sample_size:
            metric_indices = rng.choice(
                len(matrix),
                size=args.metric_sample_size,
                replace=False,
            )
        else:
            metric_indices = np.arange(len(matrix))

        for k in range(args.k_min, args.k_max + 1):
            model = MiniBatchKMeans(
                n_clusters=k,
                init="k-means++",
                n_init=20,
                max_iter=300,
                batch_size=min(4096, len(matrix)),
                random_state=args.random_state + offset * 100 + k,
                reassignment_ratio=0.01,
            )
            labels = model.fit_predict(matrix)

            metric_matrix = matrix[metric_indices]
            metric_labels = labels[metric_indices]

            rows.append(
                {
                    "experiment": name,
                    "k": k,
                    "rows": len(matrix),
                    "features": len(selected),
                    "silhouette": float(
                        silhouette_score(
                            metric_matrix,
                            metric_labels,
                        )
                    ),
                    "calinski_harabasz": float(
                        calinski_harabasz_score(
                            metric_matrix,
                            metric_labels,
                        )
                    ),
                    "davies_bouldin": float(
                        davies_bouldin_score(
                            metric_matrix,
                            metric_labels,
                        )
                    ),
                    "inertia_per_row": float(
                        model.inertia_ / len(matrix)
                    ),
                }
            )

    results = pd.DataFrame(rows)
    return results


def plot_k_sweep(
    table: pd.DataFrame,
    output_dir: Path,
) -> None:
    metrics = (
        ("silhouette", "Silhouette", "más alto es mejor"),
        (
            "calinski_harabasz",
            "Calinski-Harabasz",
            "más alto es mejor",
        ),
        (
            "davies_bouldin",
            "Davies-Bouldin",
            "más bajo es mejor",
        ),
        (
            "inertia_per_row",
            "Inercia por vóxel",
            "buscar codo; no minimizar sin límite",
        ),
    )

    for experiment in table["experiment"].unique():
        subset = table[table["experiment"] == experiment].sort_values("k")
        safe_name = (
            experiment.lower()
            .replace(" + ", "_")
            .replace(" ", "_")
        )

        for metric, label, direction in metrics:
            plt.figure(figsize=(8, 6))
            plt.plot(
                subset["k"],
                subset[metric],
                marker="o",
            )
            plt.title(f"{label} según k: {experiment}")
            plt.xlabel("Número de clusters (k)")
            plt.ylabel(f"{label} ({direction})")
            plt.xticks(subset["k"])
            save_figure(
                output_dir
                / f"13_k_sweep_{safe_name}_{metric}.png"
            )


def silhouette_description(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "no disponible"
    if value < 0:
        return (
            "negativo: la separación promedio es problemática y existen "
            "asignaciones más cercanas a otro cluster"
        )
    if value < 0.10:
        return "muy cercano a cero: existe fuerte solapamiento"
    if value < 0.25:
        return "positivo pero bajo: los clusters se solapan considerablemente"
    if value < 0.50:
        return "separación moderada"
    return "separación relativamente marcada"


def generate_report(
    args: argparse.Namespace,
    summary: dict[str, Any],
    metrics_table: pd.DataFrame,
    agreement: pd.DataFrame,
    top_features: dict[str, list[str]],
    k_sweep: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines: list[str] = [
        "# Informe de interpretación ADC-DWI",
        "",
        "## 1. Estado del dataset",
        "",
        f"- Vóxeles: **{summary['rows_voxels']:,}**.",
        f"- Pacientes: **{summary['patients']}**.",
        f"- Columnas totales: **{summary['columns_total']:,}**.",
        f"- Características ADC: **{summary['adc_features']:,}**.",
        f"- Características DWI: **{summary['dwi_features']:,}**.",
        (
            f"- Valores faltantes globales: "
            f"**{100 * summary['missing_fraction_global']:.4f}%**."
        ),
        f"- Características constantes: **{summary['constant_features']}**.",
        "",
    ]

    if not summary["complete_expected_cohort"]:
        lines.extend(
            [
                "> **Advertencia crítica:** el dataset no contiene la cohorte "
                f"esperada de {summary['expected_patients']} pacientes. "
                f"Contiene {summary['patients']}. Los resultados no deben "
                "presentarse como un experimento de la cohorte completa.",
                "",
            ]
        )

    lines.extend(
        [
            "Cada fila representa un vóxel de una lesión. `patient_id` indica "
            "el paciente y `voxel_index` representa la posición secuencial "
            "usada para emparejar ADC y DWI. Las columnas `ADC_*` y `DWI_*` "
            "son valores de mapas radiómicos voxel-based.",
            "",
            "## 2. Métricas del K-Means con k=3",
            "",
        ]
    )

    if metrics_table.empty:
        lines.append("No se encontró `metrics.json`.")
    else:
        for _, row in metrics_table.iterrows():
            silhouette = row.get("silhouette")
            lines.extend(
                [
                    f"### {row['display_name']}",
                    "",
                    f"- Filas de ajuste: {row.get('rows')}.",
                    f"- Características utilizadas: {row.get('features')}.",
                    (
                        f"- Silhouette: **{silhouette:.6f}** — "
                        f"{silhouette_description(silhouette)}."
                        if pd.notna(silhouette)
                        else "- Silhouette: no disponible."
                    ),
                    (
                        f"- Calinski-Harabasz: "
                        f"**{row.get('calinski_harabasz'):.6f}**."
                        if pd.notna(row.get("calinski_harabasz"))
                        else "- Calinski-Harabasz: no disponible."
                    ),
                    (
                        f"- Davies-Bouldin: "
                        f"**{row.get('davies_bouldin'):.6f}**."
                        if pd.notna(row.get("davies_bouldin"))
                        else "- Davies-Bouldin: no disponible."
                    ),
                    (
                        f"- Inercia: **{row.get('inertia'):.6f}**."
                        if pd.notna(row.get("inertia"))
                        else "- Inercia: no disponible."
                    ),
                    "",
                ]
            )

        lines.extend(
            [
                "No compares estas métricas como si ADC, DWI y ADC+DWI fueran "
                "exactamente el mismo espacio. Cambian la cantidad y naturaleza "
                "de las variables. La comparación más sólida es evaluar varios "
                "valores de k dentro de cada experimento.",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Acuerdo entre los clusterings",
            "",
            "ARI y NMI comparan particiones sin exigir que los números de cluster "
            "coincidan. Un cluster 0 puede corresponder al cluster 2 de otro "
            "modelo; las etiquetas son arbitrarias.",
            "",
        ]
    )

    if agreement.empty:
        lines.append("No se encontraron asignaciones para calcular acuerdo.")
    else:
        for _, row in agreement.iterrows():
            lines.append(
                f"- **{row['clustering_a']} vs {row['clustering_b']}**: "
                f"ARI={row['adjusted_rand_index']:.6f}, "
                f"NMI={row['normalized_mutual_information']:.6f}."
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Características que definen los clusters",
            "",
            "Los archivos `top_features_*.csv` ordenan las características por "
            "el rango entre centroides en unidades estandarizadas. Un valor alto "
            "significa que esa característica cambia mucho entre clusters; no "
            "significa por sí sola importancia causal, valor clínico ni "
            "significancia estadística.",
            "",
        ]
    )

    for experiment, features in top_features.items():
        lines.append(f"### {EXPERIMENTS.get(experiment, experiment)}")
        for feature in features[:10]:
            lines.append(f"- `{feature}`")
        lines.append("")

    if not k_sweep.empty:
        lines.extend(
            [
                "## 5. Evaluación de k",
                "",
                "Elegir `k=3` de antemano obliga al algoritmo a producir tres "
                "grupos. El barrido k=2..6 permite comprobar si tres tiene apoyo "
                "geométrico.",
                "",
            ]
        )

        for experiment in k_sweep["experiment"].unique():
            subset = k_sweep[
                k_sweep["experiment"] == experiment
            ]
            best_silhouette = subset.loc[
                subset["silhouette"].idxmax()
            ]
            best_db = subset.loc[
                subset["davies_bouldin"].idxmin()
            ]
            lines.extend(
                [
                    f"### {experiment}",
                    "",
                    (
                        f"- Mejor Silhouette: k={int(best_silhouette['k'])}, "
                        f"valor={best_silhouette['silhouette']:.6f}."
                    ),
                    (
                        f"- Mejor Davies-Bouldin: k={int(best_db['k'])}, "
                        f"valor={best_db['davies_bouldin']:.6f}."
                    ),
                    "",
                ]
            )

    lines.extend(
        [
            "## 6. Qué no demuestran estos resultados",
            "",
            "- K-Means siempre genera el número de clusters solicitado.",
            "- Los clusters no son automáticamente hábitats biológicos.",
            "- Una PCA 2D es solo una proyección y puede ocultar separación "
            "presente en dimensiones superiores.",
            "- Las características más separadoras pueden reflejar filtros "
            "redundantes, adquisición, discretización o preprocesamiento.",
            "- Sin coordenadas espaciales no se puede comprobar conectividad, "
            "fragmentación ni localización anatómica de los clusters.",
            "- Con 10 pacientes esto sigue siendo una exploración, no una "
            "validación clínica.",
            "",
            "## 7. Archivos visuales principales",
            "",
            "- `01_voxeles_por_paciente.png`: peso de cada paciente.",
            "- `04_metric_silhouette.png`: separación media.",
            "- `08_patient_heatmap_*.png`: composición de hábitats por paciente.",
            "- `09_contingency_*.png`: correspondencia entre modelos.",
            "- `10_top_features_*.png`: variables que más separan centroides.",
            "- `11_centroid_profile_*.png`: dirección de cada centroide.",
            "- `12_pca_*.png`: proyección bidimensional.",
            "- `13_k_sweep_*.png`: evidencia relativa para elegir k.",
        ]
    )

    (output_dir / "INFORME_INTERPRETACION.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    ensure_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Cargando dataset: %s", args.dataset)
    dataset = pd.read_csv(
        args.dataset,
        dtype={"patient_id": str},
    )

    if dataset.empty:
        raise RuntimeError("El dataset está vacío.")
    if "patient_id" not in dataset.columns:
        raise KeyError("No existe la columna patient_id.")

    adc_columns = modality_feature_columns(
        dataset.columns,
        "ADC",
    )
    dwi_columns = modality_feature_columns(
        dataset.columns,
        "DWI",
    )
    if not adc_columns or not dwi_columns:
        raise RuntimeError(
            "No se encontraron características ADC y DWI válidas."
        )

    summary = summarize_dataset(
        dataset,
        feature_columns=adc_columns + dwi_columns,
        output_dir=args.output_dir,
        expected_patients=args.expected_patients,
        top_features=args.top_features,
    )

    metrics_payload, metrics_table = analyze_metrics(
        args.kmeans_dir,
        args.output_dir,
    )
    _, agreement = analyze_assignments(
        args.kmeans_dir,
        args.output_dir,
    )
    top_features = analyze_models(
        args.kmeans_dir,
        args.output_dir,
        top_n=args.top_features,
    )
    plot_existing_pca(
        args.kmeans_dir,
        args.output_dir,
        metrics_payload,
    )

    k_sweep = pd.DataFrame()
    if not args.skip_k_sweep:
        k_sweep = evaluate_k_range(
            dataset,
            adc_columns,
            dwi_columns,
            args,
        )
        k_sweep.to_csv(
            args.output_dir / "evaluacion_k_2_a_6.csv",
            index=False,
        )
        plot_k_sweep(k_sweep, args.output_dir)

    generate_report(
        args,
        summary,
        metrics_table,
        agreement,
        top_features,
        k_sweep,
        args.output_dir,
    )

    LOGGER.info("Informe generado en: %s", args.output_dir)
    LOGGER.info(
        "Abra primero: %s",
        args.output_dir / "INFORME_INTERPRETACION.md",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())