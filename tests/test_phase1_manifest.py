import unittest

import numpy as np
import pandas as pd
import SimpleITK as sitk

from scripts.habitats.enumerate_lesion_manifest import _component_rows
from scripts.habitats.prepare_case_manifest import (
    clean_identifier,
    derive_annotation_provenance,
    normalize_relative_path,
    normalize_cases,
)


class ManifestNormalizationTests(unittest.TestCase):
    def test_pooch25_is_human_despite_stale_flags(self):
        path = (
            "data/labels/csPCa_lesion_delineations/human_expert/"
            "Pooch25/10008_1000008.nii.gz"
        )
        self.assertEqual(
            derive_annotation_provenance(path),
            ("human", "pooch25", "binary"),
        )

    def test_numeric_identifier_does_not_gain_decimal_suffix(self):
        self.assertEqual(clean_identifier(1000008.0), "1000008")
        self.assertIsNone(clean_identifier(np.nan))

    def test_prostate158_path_is_zero_padded(self):
        self.assertEqual(
            normalize_relative_path(
                "data/prostate158/1/t2_tumor_reader1.nii.gz", "prostate158"
            ),
            "data/prostate158/001/t2_tumor_reader1.nii.gz",
        )

    def test_prostate158_gets_synthetic_study_id(self):
        raw = pd.DataFrame(
            [
                {
                    "patient_id": 1,
                    "study_id": np.nan,
                    "case_csPCa": 1,
                    "case_ISUP": np.nan,
                    "human_delineation": np.nan,
                    "AI_delineation": np.nan,
                    "t2w_path": "data/prostate158/1/t2.nii.gz",
                    "adc_path": "data/prostate158/1/adc.nii.gz",
                    "hbv_path": "data/prostate158/1/dwi.nii.gz",
                    "csPCa_lesion_delineation_path": (
                        "data/prostate158/1/t2_tumor_reader1.nii.gz"
                    ),
                    "whole_gland_path": np.nan,
                    "zonal_path": np.nan,
                }
            ]
        )
        manifest = normalize_cases(raw)
        self.assertEqual(manifest.loc[0, "study_id"], "p158_1")
        self.assertEqual(manifest.loc[0, "protocol_role"], "external_technical")
        self.assertEqual(
            manifest.loc[0, "lesion_mask_path"],
            "data/prostate158/001/adc_tumor_reader1.nii.gz",
        )
        self.assertEqual(
            manifest.loc[0, "whole_gland_path"],
            "data/prostate158/001/t2_anatomy_reader1.nii.gz",
        )


class LesionEnumerationTests(unittest.TestCase):
    def test_26_connected_components_and_physical_volume(self):
        array = np.zeros((3, 6, 6), dtype=np.uint8)
        array[1, 1, 1] = 1
        array[1, 2, 2] = 1  # diagonal contact: same component with 26-connectivity
        array[1, 5, 5] = 1
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((1.0, 1.0, 3.0))
        rows = _component_rows(image, array > 0, original_label=None)
        self.assertEqual(len(rows), 2)
        volumes = sorted(row["volume_ml_native"] for row in rows)
        self.assertAlmostEqual(volumes[0], 0.003)
        self.assertAlmostEqual(volumes[1], 0.006)


if __name__ == "__main__":
    unittest.main()
