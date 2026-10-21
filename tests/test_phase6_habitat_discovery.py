from pathlib import Path

import numpy as np
import yaml

from scripts.habitats.discover_phase6_habitats import (
    DEFAULT_CONFIG,
    canonical_order,
    deterministic_indices,
    fit_weighted_pca,
    icc_absolute_agreement_single,
    nearest_centroid_labels,
    patient_lesion_weights,
    select_panel_b_features,
    weighted_quantile,
)


def test_icc_absolute_agreement_is_one_for_identical_repeats():
    subjects = np.asarray([1.0, 2.0, 4.0, 8.0])
    repeats = np.column_stack([subjects, subjects, subjects])
    assert np.isclose(icc_absolute_agreement_single(repeats), 1.0)


def test_weighted_quantile_respects_large_weight():
    values = np.asarray([0.0, 10.0, 20.0])
    weights = np.asarray([1.0, 100.0, 1.0])
    assert np.isclose(weighted_quantile(values, weights, 0.5), 10.0)


def test_patient_and_lesion_weights_balance_hierarchy():
    patients = np.asarray(["p1", "p1", "p1", "p2", "p2"], dtype=object)
    lesions = np.asarray(["l1", "l1", "l2", "l3", "l3"], dtype=object)
    weights = patient_lesion_weights(patients, lesions)
    assert np.isclose(weights[patients == "p1"].sum(), weights[patients == "p2"].sum())
    assert np.isclose(weights[lesions == "l1"].sum(), weights[lesions == "l2"].sum())


def test_weighted_pca_obeys_component_limit_and_variance_target():
    rng = np.random.default_rng(3)
    first = rng.normal(size=500)
    matrix = np.column_stack(
        [first, first + rng.normal(scale=0.01, size=500), rng.normal(scale=0.05, size=500)]
    )
    result = fit_weighted_pca(
        matrix, np.ones(len(matrix)), variance_retained=0.90, maximum_components=2
    )
    assert result["component_count"] <= 2
    assert result["retained_variance"] >= 0.90


def test_canonical_order_prioritizes_low_adc_then_high_hbv():
    names = ["t2w_intensity", "adc_intensity", "hbv_intensity"]
    centroids = np.asarray(
        [
            [0.0, 1.0, 2.0],
            [0.0, -2.0, 1.0],
            [0.0, -2.0, 3.0],
        ]
    )
    assert canonical_order(centroids, names).tolist() == [2, 1, 0]


def test_deterministic_sampling_is_reproducible_and_capped():
    first = deterministic_indices(100, 12, 42, "lesion")
    second = deterministic_indices(100, 12, 42, "lesion")
    assert len(first) == 12
    assert np.array_equal(first, second)
    assert len(np.unique(first)) == 12


def test_nearest_centroid_assignment_returns_distance():
    matrix = np.asarray([[0.0, 0.0], [9.0, 9.0]])
    centroids = np.asarray([[0.0, 0.0], [10.0, 10.0]])
    labels, distances = nearest_centroid_labels(matrix, centroids)
    assert labels.tolist() == [0, 1]
    np.testing.assert_allclose(distances, [0.0, np.sqrt(2.0)])


def test_redundancy_filter_preserves_intensities():
    config = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    names = [
        "t2w_intensity",
        "adc_intensity",
        "hbv_intensity",
        "t2w_original_firstorder_Mean",
    ]
    base = np.linspace(-2, 2, 100)
    matrix = np.column_stack([base, base[::-1], np.sin(base), base])
    sample = {
        "matrix": matrix,
        "weights": np.ones(len(matrix)),
        "lesion_count": 10,
    }
    stability_names = ["t2w_original_firstorder_Mean"]
    stability = np.asarray([[0.95, 10]])
    selected, table, _ = select_panel_b_features(
        names, stability_names, stability, sample, config
    )
    assert names[:3] == selected[:3]
    radiomic = table.loc[
        table["feature_name"].eq("t2w_original_firstorder_Mean")
    ].iloc[0]
    assert not bool(radiomic["selected_for_clustering"])
    assert radiomic["exclusion_reason"] == "redundant_weighted_spearman"
