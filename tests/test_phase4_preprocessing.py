import unittest

import numpy as np
import SimpleITK as sitk

from scripts.habitats.preprocess_phase4_modalities import (
    adc_plausibility,
    n4_correct_t2w,
    robust_clip_and_normalize,
    robust_location_scale,
    same_geometry,
)


class RobustNormalizationTests(unittest.TestCase):
    def test_robust_normalization_preserves_explicit_validity(self):
        array = np.arange(120, dtype=np.float32).reshape(4, 5, 6)
        valid = np.zeros_like(array, dtype=bool)
        valid[:, 1:5, 1:6] = True
        roi = np.zeros_like(array, dtype=bool)
        roi[:, 2:5, 2:6] = True

        normalized, metrics = robust_clip_and_normalize(
            array,
            roi,
            valid,
            (0.5, 99.5),
        )

        self.assertTrue(np.isfinite(normalized).all())
        self.assertEqual(np.count_nonzero(normalized[~valid]), 0)
        center, scale, _ = robust_location_scale(normalized[roi])
        self.assertAlmostEqual(center, 0.0, places=6)
        self.assertAlmostEqual(scale, 1.0, places=6)
        self.assertAlmostEqual(metrics["normalized_roi_median"], 0.0, places=6)
        self.assertAlmostEqual(
            metrics["normalized_roi_robust_scale"], 1.0, places=6
        )

    def test_iqr_fallback_is_available_when_mad_is_zero(self):
        values = np.asarray([0, 1, 1, 1, 1, 1, 2, 3], dtype=float)
        center, scale, method = robust_location_scale(values)
        self.assertEqual(center, 1.0)
        self.assertGreater(scale, 0)
        self.assertEqual(method, "iqr_divided_by_1.349")

    def test_adc_plausibility_only_flags_without_rescaling(self):
        settings = {
            "numerical_plausibility": {
                "roi_median_minimum": 100,
                "roi_median_maximum": 5000,
                "roi_p995_minimum": 200,
                "roi_p995_maximum": 10000,
            }
        }
        status, reasons = adc_plausibility(
            {"raw_roi_p50": 1500.0, "raw_roi_p995": 3000.0},
            settings,
        )
        self.assertEqual(status, "numerically_plausible_scanner_scaled_adc")
        self.assertEqual(reasons, "")

        status, reasons = adc_plausibility(
            {"raw_roi_p50": 15.0, "raw_roi_p995": 30.0},
            settings,
        )
        self.assertEqual(status, "warning")
        self.assertIn("roi_median", reasons)
        self.assertIn("roi_p995", reasons)


class N4Tests(unittest.TestCase):
    def test_masked_n4_preserves_geometry_and_finite_values(self):
        z, y, x = np.indices((8, 32, 32))
        gland = ((x - 16) ** 2 + (y - 16) ** 2 < 10**2).astype(np.uint8)
        base = 100 + 20 * np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / 80)
        bias = np.exp((x - 16) / 100)
        array = (base * bias).astype(np.float32)

        image = sitk.GetImageFromArray(array)
        image.SetSpacing((1.0, 1.0, 3.0))
        mask = sitk.GetImageFromArray(gland)
        mask.CopyInformation(image)

        corrected, metrics = n4_correct_t2w(
            image,
            mask,
            {
                "n4_shrink_factor": 2,
                "n4_maximum_iterations": [2, 2],
                "n4_convergence_threshold": 1.0e-4,
            },
        )

        self.assertTrue(same_geometry(image, corrected))
        self.assertTrue(
            np.isfinite(sitk.GetArrayFromImage(corrected)).all()
        )
        self.assertTrue(metrics["n4_applied"])
        self.assertGreater(metrics["n4_correction_factor_p95"], 0)


if __name__ == "__main__":
    unittest.main()
