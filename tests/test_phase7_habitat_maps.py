import numpy as np

from scripts.habitats.reconstruct_phase7_habitat_maps import (
    assign_habitats,
    exposed_surface_area_mm2,
    habitat_descriptors,
    pairwise_adjacency,
    remove_small_components,
    safe_feature_name,
)


def identity_model():
    return {
        "imputation": np.asarray([0.0, 0.0]),
        "center": np.asarray([0.0, 0.0]),
        "scale": np.asarray([1.0, 1.0]),
        "pca": None,
        "centroids_transformed": np.asarray(
            [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]
        ),
    }


def test_assignment_uncertainty_has_expected_endpoints():
    matrix = np.asarray([[0.0, 0.0], [1.0, 0.0]])
    labels, uncertainty, distance = assign_habitats(matrix, identity_model())
    assert labels.tolist() == [1, 1]
    np.testing.assert_allclose(distance, [0.0, 1.0])
    np.testing.assert_allclose(uncertainty, [0.0, 1.0])


def test_remove_small_components_keeps_primary_large_component():
    labels = np.zeros((1, 4, 5), dtype=np.uint8)
    labels[0, 0, 0] = 1
    labels[0, 2, 2:4] = 1
    regularized = remove_small_components(
        labels, voxel_volume_ml=0.01, minimum_volume_ml=0.015, connectivity=26
    )
    assert regularized[0, 0, 0] == 0
    assert regularized[0, 2, 2] == regularized[0, 2, 3] == 1
    assert labels[0, 0, 0] == 1


def test_single_voxel_surface_uses_physical_face_areas():
    mask = np.ones((1, 1, 1), dtype=bool)
    assert np.isclose(exposed_surface_area_mm2(mask, (1.0, 2.0, 3.0)), 22.0)


def test_pairwise_adjacency_reports_shared_x_face_area():
    labels = np.asarray([[[1, 2]]], dtype=np.uint8)
    adjacency = pairwise_adjacency(labels, 3, (1.0, 2.0, 3.0))
    assert adjacency[(1, 2)] == (1, 6.0)
    assert adjacency[(1, 3)] == (0, 0.0)


def test_habitat_descriptors_conserve_fraction_and_volume():
    coordinates = np.asarray(
        [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]], dtype=np.int32
    )
    labels = np.asarray([1, 1, 2, 3], dtype=np.uint8)
    uncertainty = np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    distance = np.asarray([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    selected = np.column_stack([np.arange(4), np.arange(4) + 10.0])
    config = {
        "descriptors": {
            "lesion_core": {"threshold_fraction_of_maximum_distance": 0.5}
        }
    }
    result = habitat_descriptors(
        labels,
        labels,
        uncertainty,
        distance,
        selected,
        ["a", "b"],
        coordinates,
        (1, 2, 2),
        (1.0, 1.0, 1.0),
        3,
        config,
    )
    assert np.isclose(
        result["h1_fraction"] + result["h2_fraction"] + result["h3_fraction"],
        1.0,
    )
    assert np.isclose(
        result["h1_volume_ml"]
        + result["h2_volume_ml"]
        + result["h3_volume_ml"],
        result["lesion_volume_ml"],
    )
    assert np.isclose(result["shannon_entropy"], -(0.5 * np.log(0.5) + 2 * 0.25 * np.log(0.25)))


def test_feature_names_are_csv_safe():
    assert safe_feature_name("T2W original/Mean") == "t2w_original_mean"
