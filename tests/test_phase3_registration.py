import unittest

import numpy as np
import pandas as pd
import SimpleITK as sitk

from scripts.habitats.evaluate_phase3_registration import robust_limits
from scripts.habitats.register_phase3_multimodal import (
    availability_on_common,
    geometry_exact,
    identity_metrics,
    make_common_reference,
    physical_identity_transform,
    select_candidate_transform,
    select_eligible_cases,
    transform_details,
)


class Phase3SelectionTests(unittest.TestCase):
    def test_selection_excludes_hard_fail_and_locked_test(self):
        manifest = pd.DataFrame(
            [
                {"case_id": "dev_ok", "protocol_role": "primary", "split_role": "development"},
                {"case_id": "dev_bad", "protocol_role": "primary", "split_role": "development"},
                {"case_id": "test", "protocol_role": "primary", "split_role": "locked_test"},
                {
                    "case_id": "external",
                    "protocol_role": "external_technical",
                    "split_role": "external_technical",
                },
            ]
        )
        flags = pd.DataFrame(
            [
                {
                    "case_id": case_id,
                    "hard_fail": case_id == "dev_bad",
                    "review_required": False,
                    "registration_strategy": "identity",
                }
                for case_id in manifest["case_id"]
            ]
        )
        reviews = pd.DataFrame(
            columns=["case_id", "review_status", "review_decision"]
        )
        config = {
            "selection": {
                "accepted_visual_decisions": ["accept"],
                "expected_development_cases": 1,
                "expected_external_cases": 1,
            }
        }
        selected = select_eligible_cases(manifest, flags, reviews, config)
        self.assertEqual(set(selected["case_id"]), {"dev_ok", "external"})
        self.assertFalse(selected["split_role"].eq("locked_test").any())


class Phase3GeometryTests(unittest.TestCase):
    def test_common_grid_preserves_center_extent(self):
        image = sitk.Image((5, 7, 3), sitk.sitkFloat32)
        image.SetSpacing((0.5, 0.5, 3.0))
        image.SetOrigin((2.0, 3.0, 4.0))
        reference = make_common_reference(image, [1.0, 1.0, 3.0])
        self.assertEqual(reference.GetSize(), (3, 4, 3))
        self.assertEqual(reference.GetSpacing(), (1.0, 1.0, 3.0))
        self.assertEqual(reference.GetOrigin(), image.GetOrigin())

    def test_outputs_resampled_to_reference_have_exact_geometry(self):
        image = sitk.Image((4, 4, 2), sitk.sitkFloat32) + 1
        reference = make_common_reference(image, [1.0, 1.0, 1.0])
        resampled = sitk.Resample(image, reference)
        self.assertTrue(geometry_exact(reference, resampled))

    def test_availability_distinguishes_missing_field_of_view(self):
        moving = sitk.Image((2, 2, 2), sitk.sitkFloat32)
        reference = sitk.Image((4, 2, 2), sitk.sitkFloat32)
        available = availability_on_common(
            moving, reference, sitk.Transform(3, sitk.sitkIdentity)
        )
        array = sitk.GetArrayFromImage(available)
        self.assertEqual(int(array.sum()), 8)
        self.assertEqual(int(array.size), 16)

    def test_euler_transform_details_are_finite_and_in_physical_units(self):
        transform = sitk.Euler3DTransform()
        transform.SetRotation(np.radians(1), np.radians(2), np.radians(3))
        transform.SetTranslation((4.0, 5.0, 6.0))
        details = transform_details(transform)
        self.assertTrue(details["parameters_finite"])
        self.assertAlmostEqual(details["rotation_z_deg"], 3.0)
        self.assertAlmostEqual(details["translation_y_mm"], 5.0)

    def test_worse_candidate_falls_back_to_physical_identity(self):
        fixed = sitk.Image((4, 4, 2), sitk.sitkFloat32)
        moving = sitk.Image((4, 4, 2), sitk.sitkFloat32)
        lesion = sitk.Image((4, 4, 2), sitk.sitkUInt8)
        lesion[1, 1, 1] = 1
        identity = physical_identity_transform(fixed)
        candidate = sitk.Euler3DTransform(identity)
        candidate.SetTranslation((20.0, 0.0, 0.0))
        selected, metrics = select_candidate_transform(
            candidate,
            {"pre_metric": -0.2, "post_metric": -0.1, "metric_improvement": -0.1},
            identity,
            [moving],
            lesion,
            fixed,
            {
                "minimum_full_resolution_metric_improvement": 0.0,
                "minimum_lesion_fov_fraction": 0.99,
            },
        )
        self.assertEqual(metrics["transform_selection"], "physical_identity_fallback")
        self.assertIn("metric_not_improved", metrics["transform_fallback_reasons"])
        self.assertEqual(tuple(selected.GetParameters()), tuple(identity.GetParameters()))

    def test_identity_metrics_report_zero_applied_motion(self):
        fixed = sitk.GetImageFromArray(np.arange(64, dtype=np.float32).reshape(4, 4, 4))
        moving = sitk.GetImageFromArray(
            np.flip(np.arange(64, dtype=np.float32)).reshape(4, 4, 4)
        )
        lesion = sitk.Image((4, 4, 4), sitk.sitkUInt8)
        lesion[1, 1, 1] = 1
        identity = physical_identity_transform(fixed)
        metrics = identity_metrics(
            fixed,
            moving,
            identity,
            None,
            lesion,
            fixed,
            10,
            "physical_identity_primary",
            "identity_primary_resample_to_match_v1_2",
        )
        self.assertEqual(metrics["metric_improvement"], 0.0)
        self.assertEqual(metrics["transform_selection"], "physical_identity_primary")
        self.assertEqual(metrics["identity_minimum_lesion_coverage"], 1.0)


class Phase3ThresholdTests(unittest.TestCase):
    def test_robust_limits_are_not_driven_by_single_extreme_value(self):
        limits = robust_limits(pd.Series([1.0] * 20 + [1000.0]))
        self.assertLess(limits["upper"], 1000.0)
        self.assertEqual(limits["fit_count"], 21)


if __name__ == "__main__":
    unittest.main()
