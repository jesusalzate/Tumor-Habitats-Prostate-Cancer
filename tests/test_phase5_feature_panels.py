import numpy as np
import SimpleITK as sitk

from scripts.habitats.build_phase5_feature_panels import (
    enumerate_components,
    match_components_to_manifest,
    partition_common_mask_by_native_centroid,
    physical_coordinates,
    radiomics_feature_names,
)


def test_physical_coordinates_respect_direction_spacing_and_origin():
    coordinates_zyx = np.asarray([[2, 3, 4]], dtype=np.int32)
    spacing = np.asarray([0.5, 1.0, 2.0])
    origin = np.asarray([10.0, 20.0, 30.0])
    direction = np.asarray(
        [
            0.0,
            -1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    )
    observed = physical_coordinates(
        coordinates_zyx, spacing, origin, direction
    )
    np.testing.assert_allclose(observed, [[7.0, 22.0, 34.0]])


def test_legacy_components_remain_separate_by_original_label():
    array = np.zeros((3, 7, 7), dtype=np.uint16)
    array[1, 2:4, 2:4] = 2
    array[1, 3:5, 3:5] = 3
    reference = sitk.GetImageFromArray(array)
    components = enumerate_components(
        array, "legacy_resampled", reference, [2, 3, 4, 5]
    )
    assert len(components) == 2
    assert [component["original_mask_label"] for component in components] == [2, 3]


def test_component_matching_uses_label_and_physical_centroid():
    components = [
        {
            "original_mask_label": 2,
            "centroid_physical_xyz": np.asarray([1.0, 2.0, 3.0]),
        },
        {
            "original_mask_label": 2,
            "centroid_physical_xyz": np.asarray([9.0, 8.0, 7.0]),
        },
    ]
    native = [
        {
            "lesion_id": "L002",
            "lesion_key": "case__L002",
            "original_mask_label": 2,
            "centroid_physical_x_mm": 9.1,
            "centroid_physical_y_mm": 8.0,
            "centroid_physical_z_mm": 7.0,
        },
        {
            "lesion_id": "L001",
            "lesion_key": "case__L001",
            "original_mask_label": 2,
            "centroid_physical_x_mm": 1.1,
            "centroid_physical_y_mm": 2.0,
            "centroid_physical_z_mm": 3.0,
        },
    ]
    matched = match_components_to_manifest(components, native)
    assert [component["lesion_id"] for component in matched] == ["L001", "L002"]
    assert all(component["native_centroid_distance_mm"] < 0.11 for component in matched)


def test_radiomics_feature_order_matches_frozen_panel():
    panel = {
        "feature_classes": {
            "firstorder": ["Mean", "Entropy"],
            "glcm": ["Contrast", "JointEntropy"],
            "glrlm": ["GrayLevelNonUniformityNormalized", "RunEntropy"],
            "ngtdm": ["Coarseness", "Complexity"],
        }
    }
    assert radiomics_feature_names(panel) == [
        "original_firstorder_Mean",
        "original_firstorder_Entropy",
        "original_glcm_Contrast",
        "original_glcm_JointEntropy",
        "original_glrlm_GrayLevelNonUniformityNormalized",
        "original_glrlm_RunEntropy",
        "original_ngtdm_Coarseness",
        "original_ngtdm_Complexity",
    ]


def test_merged_binary_component_is_partitioned_without_voxel_duplication():
    array = np.zeros((1, 3, 5), dtype=np.uint8)
    array[0, 1, 1:4] = 1
    reference = sitk.GetImageFromArray(array)
    native = [
        {
            "lesion_id": "L001",
            "lesion_key": "case__L001",
            "original_mask_label": np.nan,
            "centroid_physical_x_mm": 1.0,
            "centroid_physical_y_mm": 1.0,
            "centroid_physical_z_mm": 0.0,
        },
        {
            "lesion_id": "L002",
            "lesion_key": "case__L002",
            "original_mask_label": np.nan,
            "centroid_physical_x_mm": 3.0,
            "centroid_physical_y_mm": 1.0,
            "centroid_physical_z_mm": 0.0,
        },
    ]
    partitioned = partition_common_mask_by_native_centroid(
        array, "pooch25", reference, native, [2, 3, 4, 5]
    )
    union = partitioned[0]["mask"] | partitioned[1]["mask"]
    overlap = partitioned[0]["mask"] & partitioned[1]["mask"]
    assert np.array_equal(union, array.astype(bool))
    assert not overlap.any()
    assert all(len(component["coordinates_zyx"]) > 0 for component in partitioned)


def test_radiomics_feature_names_support_additional_original_classes():
    panel = {
        "feature_classes": {
            "gldm": ["DependenceEntropy"],
            "glszm": ["ZoneEntropy"],
        }
    }
    assert radiomics_feature_names(panel) == [
        "original_gldm_DependenceEntropy",
        "original_glszm_ZoneEntropy",
    ]
