"""Export the same 20 voxel channels used by habitat inference, for one adrenal ROI."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from habitat import (_check_geometry, _ct_features, _geometry, _image, _roi,
                     _sha256, _voxel_extractor, _write_json)


def export(image_path, mask_path, config_path, destination, label=1):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    image = _image(image_path)
    mask = _image(mask_path)
    _check_geometry(mask, _geometry(image), "Source CT and mask")
    roi = _roi(mask, label)
    extractor, config_sha = _voxel_extractor(config_path)
    matrix, names, _ = _ct_features(image, mask, roi, extractor, config_sha)
    if len(names) != 20 or names[-1] != "ct_voxel_intensity":
        raise ValueError("Expected 19 voxel radiomics channels followed by CT intensity.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".npy-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        path = stage / "voxels.npy"
        shape = (*roi.shape, len(names))
        dense = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        try:
            # The new dense file is zero outside the ROI; retain CT grid and channel order.
            for z in range(roi.shape[0]):
                dense[z] = 0
            dense[roi] = matrix
            dense.flush()
        finally:
            del dense
        (stage / "voxels_feature_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        _write_json(stage / "voxels_complete.json", {
            "status": "complete", "feature_names": names, "shape_zyxc": list(shape),
            "npy_file_bytes": path.stat().st_size,
            "signature_payload": {"config_sha256": config_sha},
            "input": {"geometry": _geometry(mask), "label": label, "mask_sha256": _sha256(mask_path),
                      "image_sha256": _sha256(image_path)},
        })
        os.rename(stage, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--mask-label", type=int, default=1)
    parser.add_argument("--voxel-yaml", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    export(args.image, args.mask, args.voxel_yaml, args.output_dir, args.mask_label)


if __name__ == "__main__":
    main()
