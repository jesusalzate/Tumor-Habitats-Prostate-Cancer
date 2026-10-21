import unittest

import numpy as np
import SimpleITK as sitk

import pandas as pd

from scripts.habitats.compute_phase2_qc_metrics import (
    containment_fractions,
    geometry_equal,
    intensity_statistics,
    physical_coverage_fraction,
)
from scripts.habitats.render_phase2_qc_overlays import robust_display, selected_slices
from scripts.habitats.apply_phase2_qc_rules import (
    containment_requires_review,
    robust_log_fence,
)


def image_from_array(array, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    image = sitk.GetImageFromArray(np.asarray(array))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


class GeometryTests(unittest.TestCase):
    def test_geometry_equality_includes_origin(self):
        first = image_from_array(np.zeros((3, 4, 5), dtype=np.uint8))
        second = image_from_array(np.zeros((3, 4, 5), dtype=np.uint8))
        self.assertTrue(geometry_equal(first, second))
        second.SetOrigin((0.1, 0.0, 0.0))
        self.assertFalse(geometry_equal(first, second))

    def test_physical_coverage_uses_target_fov(self):
        mask_array = np.zeros((2, 2, 4), dtype=np.uint8)
        mask_array[0, 0, :] = 1
        mask = image_from_array(mask_array)
        target = image_from_array(np.zeros((2, 2, 2), dtype=np.uint8))
        self.assertAlmostEqual(physical_coverage_fraction(mask, target), 0.5)

    def test_containment_with_physical_tolerance(self):
        lesion_array = np.zeros((3, 7, 7), dtype=np.uint8)
        lesion_array[1, 3, 3] = 1
        lesion_array[1, 3, 5] = 1
        gland_array = np.zeros_like(lesion_array)
        gland_array[1, 3, 3] = 1
        lesion = image_from_array(lesion_array)
        gland = image_from_array(gland_array)
        exact, tolerant = containment_fractions(lesion, gland)
        self.assertEqual(exact, 0.5)
        self.assertEqual(tolerant, 1.0)


class IntensityTests(unittest.TestCase):
    def test_nonfinite_values_are_reported_and_excluded_from_percentiles(self):
        array = np.array([[[0.0, 1.0], [np.nan, np.inf]]])
        roi = np.ones_like(array, dtype=bool)
        metrics = intensity_statistics(array, roi)
        self.assertEqual(metrics["nan_count"], 1)
        self.assertEqual(metrics["inf_count"], 1)
        self.assertEqual(metrics["roi_p50"], 0.5)
        self.assertEqual(metrics["roi_finite_fraction"], 0.5)

    def test_display_is_bounded_and_handles_nonfinite_values(self):
        array = np.array([[[0.0, 1.0, 2.0, np.nan]]])
        displayed = robust_display(array)
        self.assertTrue(np.isfinite(displayed).all())
        self.assertGreaterEqual(float(displayed.min()), 0.0)
        self.assertLessEqual(float(displayed.max()), 1.0)

    def test_slices_prioritize_largest_lesion_areas(self):
        lesion = np.zeros((5, 4, 4), dtype=bool)
        lesion[1, :2, :2] = True
        lesion[3, :, :] = True
        self.assertEqual(selected_slices(lesion, maximum=1), [3])

    def test_robust_log_fence_ignores_single_extreme_value(self):
        values = pd.Series([10.0] * 20 + [1_000_000.0])
        fence = robust_log_fence(values)
        self.assertLess(fence["upper"], 1_000_000.0)
        self.assertEqual(fence["fit_count"], 21)

    def test_containment_can_be_informational_only(self):
        geometry = {"lesion_inside_gland_with_tolerance_action": "informational_only"}
        self.assertFalse(containment_requires_review(0.0, geometry))

    def test_legacy_containment_rule_is_preserved(self):
        geometry = {
            "lesion_inside_gland_with_tolerance_action": "manual_review",
            "lesion_inside_gland_with_tolerance_review_minimum_fraction": 0.75,
        }
        self.assertTrue(containment_requires_review(0.5, geometry))


if __name__ == "__main__":
    unittest.main()
