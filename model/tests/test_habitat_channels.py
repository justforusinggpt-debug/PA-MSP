"""Regression checks for the image, array and label-remapping paths on synthetic data."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk

DEPLOY = Path(__file__).resolve().parents[1] / "pa_msp_deployment"
sys.path.insert(0, str(DEPLOY))
import habitat
from export_voxel_features import export
from predict_case import clinical_values, read_expected_row
from reference_kmeans_remap import HABITAT_CHANNELS, apply_reference, build_reference, check_reference


class HabitatChannelsTest(unittest.TestCase):
    def test_ct_dense_and_legacy_inputs_agree(self):
        config = DEPLOY / "configs" / "config19.yaml"
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            z, y, x = np.indices((12, 13, 14))
            intensities = (x*x + 3*y - 2*z - 40).astype(np.float32)
            roi = (x >= 3) & (x < 10) & (y >= 3) & (y < 10) & (z >= 2) & (z < 9)
            image, mask = (sitk.GetImageFromArray(array) for array in (intensities, roi.astype(np.uint8)))
            ct, mask_file = root / "image.nii.gz", root / "mask.nii.gz"
            sitk.WriteImage(image, str(ct))
            sitk.WriteImage(mask, str(mask_file))
            export(ct, mask_file, config, root / "dense")
            files = root / "dense"
            path = files / "voxels.npy"
            names_path = files / "voxels_feature_names.txt"
            matrix, names, _, _, _ = habitat._read_npy(path, mask_file, 1, names_path, ct)
            self.assertEqual(tuple(names), HABITAT_CHANNELS)
            np.testing.assert_array_equal(matrix[:, -1], intensities[roi])
            dense = np.load(path)
            self.assertEqual(dense.shape, (*roi.shape, 20))
            self.assertFalse(dense[~roi].any())
            labels = 1 + (x[roi] + 1) % 3  # Author-supplied IDs, independent of CT intensity.
            ref, preserved = build_reference(matrix, names, "within-roi-minmax", 873, 20,
                                             anchor_habitats=labels)
            np.testing.assert_array_equal(preserved, labels)
            span = np.ptp(matrix, axis=0)
            standardized = (matrix - matrix.min(axis=0)) / np.where(span == 0, 1., span)
            for index in range(3):
                np.testing.assert_allclose(ref["centers"][index], standardized[labels == index + 1].mean(axis=0))
            ref["voxel_yaml_sha256"] = habitat._sha256(config)
            reference = root / "anchor.json"
            habitat._write_json(reference, ref)
            processor = habitat.HabitatProcessor(config, reference)
            direct, _ = processor.from_image(image, mask, root / "direct")
            native, qc = processor.from_npy(path, mask_file, root / "from_array", names_path=names_path, source_image=ct)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(direct), sitk.GetArrayFromImage(native))
            self.assertEqual(qc["feature_names"][-1], "ct_voxel_intensity")
            with self.assertRaises(ValueError):
                check_reference(dict(ref, format="reference_kmeans_remap_v1"))

            # A verified legacy NPY can be upgraded by copying native intensity at the same voxels.
            legacy_path = files / "legacy.npy"
            np.save(legacy_path, dense[..., :19])
            legacy_names = files / "legacy_feature_names.txt"
            legacy_names.write_text("\n".join(names[:19]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completion record"):
                habitat._read_npy(legacy_path, mask_file, 1, legacy_names, ct)
            report = json.loads((files / "voxels_complete.json").read_text(encoding="utf-8"))
            report.update(feature_names=names[:19], shape_zyxc=[*roi.shape, 19],
                          npy_file_bytes=legacy_path.stat().st_size)
            habitat._write_json(files / "legacy_complete.json", report)
            converted, converted_names, _, _, _ = habitat._read_npy(legacy_path, mask_file, 1, legacy_names, ct)
            np.testing.assert_array_equal(converted, matrix)
            self.assertEqual(converted_names, names)
            dense[roi, -1] += 1
            np.save(path, dense)
            with self.assertRaisesRegex(ValueError, "ct_voxel_intensity"):
                habitat._read_npy(path, mask_file, 1, names_path, ct)

    def test_intensity_changes_clustering_and_preserves_anchor_identities(self):
        # All 19 voxel maps are constant: only the HU channel separates these three habitats.
        matrix = np.zeros((9, 20))
        matrix[:, -1] = [-100, -99, -98, 40, 41, 42, 250, 251, 252]
        labels = np.repeat([3, 1, 2], 3)
        ref, _ = build_reference(matrix, HABITAT_CHANNELS, "within-roi-minmax", 873, 20,
                                 anchor_habitats=labels)
        transformed = matrix * 5 + 90
        mapped, qc = apply_reference(transformed, HABITAT_CHANNELS, ref)
        np.testing.assert_array_equal(mapped, labels)
        self.assertEqual(qc["within_roi_minimum"][-1], -410)
        self.assertEqual(qc["within_roi_range"][-1], (252 + 100) * 5)
        np.testing.assert_array_equal(np.asarray(ref["centers"])[:, :-1], 0.)
        with self.assertRaises(ValueError):
            check_reference(dict(ref, format="pa_msp_habitat_20_v2", scaling="reference-zscore"))

    def test_single_row_patient_id(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            path = root / "clinical.csv"
            path.write_text("ID,uric_acid,albumin_globulin_ratio,potassium,phosphorus\nDEMO-A,300,1.5,3.4,1.1\n", encoding="utf-8")
            self.assertEqual(clinical_values(path, "DEMO-A")["potassium"], 3.4)
            with self.assertRaises(ValueError):
                clinical_values(path, "DEMO-B")
            path = root / "features.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerows([["ID", "feature"], ["DEMO-A.nii.gz", 4]])
            self.assertEqual(read_expected_row(path, "DEMO-A", ("feature",)), {"feature": 4.0})
            with self.assertRaises(ValueError):
                read_expected_row(path, "DEMO-B", ("feature",))


if __name__ == "__main__":
    unittest.main()
