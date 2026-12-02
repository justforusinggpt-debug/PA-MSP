"""Regression: read the 20th channel from the same voxel in the source CT."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk

MODEL = Path(__file__).resolve().parents[1] / "model" / "pa_msp_deployment"
sys.path.insert(0, str(MODEL))
from export_voxel_features import export
from habitat import _read_npy


class VoxelIntensityTest(unittest.TestCase):
    def test_dense_round_trip(self):
        rng = np.random.RandomState(17)
        volume = rng.normal(40, 70, (11, 12, 13)).astype(np.float32)
        roi = np.zeros(volume.shape, np.uint8)
        roi[2:-2, 2:-2, 2:-2] = 1
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            ct, mask, output = root / "ct.nii.gz", root / "mask.nii.gz", root / "dense"
            sitk.WriteImage(sitk.GetImageFromArray(volume), str(ct))
            sitk.WriteImage(sitk.GetImageFromArray(roi), str(mask))
            export(ct, mask, MODEL / "configs" / "config19.yaml", output)
            array = np.load(output / "voxels.npy")
            self.assertEqual(array.shape, (*roi.shape, 20))
            self.assertTrue(np.all(array[roi == 0] == 0))
            np.testing.assert_array_equal(array[roi == 1, 19], volume[roi == 1])
            matrix, names, _, _, _ = _read_npy(output / "voxels.npy", mask, 1, None, ct)
            self.assertEqual(names[-1], "ct_voxel_intensity")
            np.testing.assert_array_equal(matrix, array[roi == 1])
