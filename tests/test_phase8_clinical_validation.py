import numpy as np
import pandas as pd

from scripts.habitats.evaluate_phase8_clinical_models import (
    bh_fdr,
    bootstrap_indices,
    calibration,
    max_pirads,
    point_metrics,
)
from scripts.habitats.extract_phase8_whole_lesion_radiomics import (
    crop_box,
    select_index_lesions,
)


def test_index_lesion_is_largest_and_ignores_panel_b_and_non_development():
    descriptors = pd.DataFrame(
        {
            "case_id": ["a", "a", "a", "b", "c"],
            "lesion_id": ["L001", "L002", "L002", "L001", "L001"],
            "panel": ["panel_a", "panel_a", "panel_b", "panel_a", "panel_a"],
            "split_role": ["development"] * 4 + ["external_technical"],
            "lesion_volume_ml": [0.5, 2.0, 9.0, 1.0, 5.0],
        }
    )
    index = select_index_lesions(descriptors)
    assert index[["case_id", "lesion_id"]].values.tolist() == [
        ["a", "L002"],
        ["b", "L001"],
    ]


def test_index_lesion_tie_breaks_by_lesion_id():
    descriptors = pd.DataFrame(
        {
            "case_id": ["a", "a"],
            "lesion_id": ["L002", "L001"],
            "panel": ["panel_a", "panel_a"],
            "split_role": ["development", "development"],
            "lesion_volume_ml": [1.0, 1.0],
        }
    )
    assert select_index_lesions(descriptors)["lesion_id"].tolist() == ["L001"]


def test_crop_box_is_padded_and_clipped():
    index = np.asarray([[0, 5, 5], [1, 6, 8]])
    box = crop_box(index, (3, 10, 10), pad=2)
    assert box == (slice(0, 3), slice(3, 9), slice(3, 10))


def test_max_pirads_parses_lists_and_missing():
    assert max_pirads("4,5,N/A") == 5.0
    assert max_pirads("3") == 3.0
    assert np.isnan(max_pirads("N/A"))
    assert np.isnan(max_pirads(np.nan))


def test_bh_fdr_matches_reference_values():
    adjusted = bh_fdr(np.asarray([0.01, 0.04, 0.03, 0.20]))
    np.testing.assert_allclose(adjusted, [0.04, 0.16 / 3, 0.16 / 3, 0.20])


def test_bootstrap_samples_whole_patients_and_both_classes():
    groups = np.asarray(["p1", "p1", "p2", "p3"])
    y = np.asarray([0, 0, 1, 1])
    samples = bootstrap_indices(groups, y, repetitions=20, seed=0)
    assert len(samples) == 20
    for sample in samples:
        assert 0 < y[sample].sum() < len(sample)
        counts = pd.Series(groups[sample]).value_counts()
        if "p1" in counts:
            assert counts["p1"] % 2 == 0


def test_perfectly_calibrated_predictions_have_unit_slope_and_zero_intercept():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    intercept, slope = calibration(y, p)
    assert abs(intercept) < 0.05
    assert abs(slope - 1.0) < 0.05


def test_point_metrics_on_separable_predictions():
    y = np.asarray([0, 0, 1, 1])
    metrics = point_metrics(y, np.asarray([0.1, 0.2, 0.8, 0.9]))
    assert metrics["auc"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
