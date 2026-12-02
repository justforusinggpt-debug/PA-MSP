"""Create three spatial habitat masks and align them to frozen reference centers."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

if __package__:
    from .reference_kmeans_remap import HABITAT_CHANNELS, RADIOMICS_CHANNELS, apply_reference, build_reference, check_reference
else:
    from reference_kmeans_remap import HABITAT_CHANNELS, RADIOMICS_CHANNELS, apply_reference, build_reference, check_reference


FEATURE_COUNT = len(HABITAT_CHANNELS)
GEOMETRY_FIELDS = {
    "size_xyz": "GetSize",
    "spacing_xyz": "GetSpacing",
    "origin_xyz": "GetOrigin",
    "direction": "GetDirection",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json(path, content):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _check_reference_structure(ref):
    check_reference(ref)
    names = ref["feature_names"]
    if (len(names) != FEATURE_COUNT or any(not isinstance(name, str) or not name for name in names)
            or ref.get("algorithm") != "lloyd"
            or ref.get("distance") != "squared_euclidean"
            or ref.get("matching") != "minimum_cost_one_to_one_assignment"
            or type(ref.get("seed")) is not int or not 0 <= ref["seed"] < 2 ** 32
            or type(ref.get("n_init")) is not int or ref["n_init"] < 1):
        raise ValueError("Reference must lock 20 named features, a Lloyd KMeans seed, n_init and squared-distance assignment.")


def load_reference(path):
    """Read the 20-dimensional reference for this side."""
    ref = _read_json(path)
    _check_reference_structure(ref)
    return ref


def _image(value):
    image = value if isinstance(value, sitk.Image) else sitk.ReadImage(str(value))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("CT and masks must be scalar three-dimensional images.")
    return image


def _geometry(image):
    return {name: list(getattr(image, getter)()) for name, getter in GEOMETRY_FIELDS.items()}


def _check_geometry(image, specified, label):
    actual = _geometry(image)
    for name, value in specified.items():
        if name not in actual:
            continue
        if name == "size_xyz":
            agrees = actual[name] == list(value)
        else:
            agrees = np.allclose(actual[name], value, rtol=1e-5, atol=1e-5)
        if not agrees:
            raise ValueError("%s: %s differs (%s vs %s)." % (label, name, actual[name], value))


def _roi(mask, label):
    if not isinstance(label, int) or not 1 <= label <= 255:
        raise ValueError("Adrenal mask label must be an integer in 1..255.")
    values = sitk.GetArrayViewFromImage(mask)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError("Adrenal mask contains noninteger or nonfinite values.")
    roi = values == label
    if np.count_nonzero(roi) < 3:
        raise ValueError("At least three voxels of the specified adrenal label are needed.")
    return roi


def _anchor_partition(path):
    anchor = _image(path)
    values = sitk.GetArrayViewFromImage(anchor)
    if not np.array_equal(np.unique(values), [0, 1, 2, 3]):
        raise ValueError("Historical habitat mask must contain exactly background 0 and H1/H2/H3 as 1/2/3.")
    return anchor, values != 0


def _read_npy(features, mask, label, names_path, source_image=None):
    features = Path(features)
    original_mask = None if isinstance(mask, sitk.Image) else Path(mask)
    mask = _image(mask)
    roi = _roi(mask, label)
    stem = features.name[:-8] if features.name.endswith(".nii.npy") else features.stem
    names_path = Path(names_path or features.with_name(stem + "_feature_names.txt"))
    names = names_path.read_text(encoding="utf-8-sig").splitlines()
    legacy = tuple(names) == RADIOMICS_CHANNELS
    if not legacy and tuple(names) != HABITAT_CHANNELS:
        raise ValueError("Expected the 19 locked voxel maps in order, with ct_voxel_intensity as channel 20.")
    dense = np.load(features, mmap_mode="r", allow_pickle=False)
    try:
        if dense.shape != (*roi.shape, len(names)) or not np.issubdtype(dense.dtype, np.floating):
            raise ValueError("Feature array must match the voxel grid and its ordered channel names.")
        shape = list(dense.shape)
        matrix = np.asarray(dense[roi], dtype=np.float64)
    finally:
        del dense

    marker = features.with_name(stem + "_complete.json")
    provenance = {"mode": "precomputed_npy", "feature_file": str(features),
                  "geometry_verification": "array_shape_only"}
    ct = None
    if source_image is not None:
        ct = _image(source_image)
        _check_geometry(mask, _geometry(ct), "Source CT and NPY mask")
    if marker.is_file():
        meta = _read_json(marker)
        recorded = meta.get("input", {})
        if (meta.get("status") != "complete"
                or meta.get("feature_names", names) != names
                or meta.get("shape_zyxc", shape) != shape
                or meta.get("npy_file_bytes", features.stat().st_size) != features.stat().st_size
                or recorded.get("label", label) != label):
            raise ValueError("NPY input disagrees with its extraction completion record.")
        geometry = recorded.get("geometry")
        if geometry:
            _check_geometry(mask, geometry, "NPY completion record and mask")
            if set(GEOMETRY_FIELDS).issubset(geometry):
                provenance["geometry_verification"] = "array_shape_and_recorded_grid"
        if original_mask is not None and recorded.get("mask_sha256"):
            if _sha256(original_mask) != recorded["mask_sha256"]:
                raise ValueError("Mask file SHA256 differs from the NPY completion record.")
            provenance["geometry_verification"] = "array_shape_and_recorded_mask_hash"
        if (source_image is not None and not isinstance(source_image, sitk.Image)
                and recorded.get("image_sha256")):
            if _sha256(source_image) != recorded["image_sha256"]:
                raise ValueError("CT file SHA256 differs from the NPY completion record.")
            provenance["source_image_sha256"] = recorded["image_sha256"]
        config_sha = meta.get("signature_payload", {}).get("config_sha256")
        if config_sha:
            provenance["voxel_yaml_sha256"] = config_sha
    if legacy and (ct is None or provenance.get("geometry_verification") != "array_shape_and_recorded_mask_hash"
                   or not provenance.get("source_image_sha256") or not provenance.get("voxel_yaml_sha256")):
        raise ValueError("Migrating a legacy 19-channel NPY requires the original CT, mask and completion "
                         "record with matching CT/mask hashes and extraction YAML hash. Otherwise re-extract from CT.")
    if ct is not None:
        intensity = sitk.GetArrayViewFromImage(ct)[roi].astype(np.float32)
        if not np.isfinite(intensity).all():
            raise ValueError("Nonfinite CT intensity in the adrenal ROI.")
        if legacy:
            matrix = np.column_stack((matrix, intensity))
            names = list(HABITAT_CHANNELS)
            provenance["input_channels"] = 19
            provenance["intensity_source"] = "appended_from_verified_same_grid_CT"
        elif not np.array_equal(matrix[:, -1], intensity):
            raise ValueError("Stored ct_voxel_intensity differs from the supplied CT in the adrenal ROI.")
    provenance["clustering_channels"] = FEATURE_COUNT
    return matrix, names, roi, mask, provenance


def _write_habitats(output_dir, mask, roi, aligned, detail):
    """Write geometry-preserving binary ROIs and the labeled array used by both."""
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        raise FileExistsError("Choose a new habitat output directory: %s." % output_dir)

    volume = np.zeros(roi.shape, dtype=np.uint8)
    volume[roi] = aligned
    image = sitk.GetImageFromArray(volume)
    image.CopyInformation(mask)
    with tempfile.TemporaryDirectory(prefix=".habitat-", dir=output_dir.parent) as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        sitk.WriteImage(image, str(stage / "habitats.nii.gz"), True)
        np.save(stage / "habitats.npy", volume, allow_pickle=False)
        for label in (1, 2, 3):
            subregion = sitk.Cast(image == label, sitk.sitkUInt8)
            sitk.WriteImage(subregion, str(stage / ("H%d.nii.gz" % label)), True)
        _write_json(stage / "mapping_and_qc.json", detail)
        stage.rename(output_dir)
    return image


class HabitatProcessor:
    """Run the supplied voxel-map extraction followed by case-wise K=3 remap."""

    def __init__(self, voxel_yaml, reference_json):
        self.reference_path = Path(reference_json)
        text = self.reference_path.read_bytes()
        self.reference = json.loads(text.decode("utf-8-sig"))
        _check_reference_structure(self.reference)
        self.reference_sha256 = hashlib.sha256(text).hexdigest()
        self.voxel_yaml = Path(voxel_yaml) if voxel_yaml is not None else None
        self.extractor = None

    def _cluster(self, matrix, names, roi, mask, output_dir, provenance):
        expected = self.reference.get("voxel_yaml_sha256")
        actual = provenance.get("voxel_yaml_sha256")
        if expected and actual and expected != actual:
            raise ValueError("Voxel extraction YAML fingerprint differs from the habitat reference.")
        aligned, detail = apply_reference(matrix, names, self.reference)
        detail.update({"reference_sha256": self.reference_sha256,
                       "reference_source": self.reference.get("reference_source"),
                       "reference_scaling": self.reference["scaling"],
                       "reference_voxel_yaml_sha256": expected,
                       "feature_names": names, "geometry": _geometry(mask), "input": provenance})
        return _write_habitats(output_dir, mask, roi, aligned, detail), detail

    def from_npy(self, features, mask, out_dir, *, names_path=None, label=1, source_image=None):
        matrix, names, roi, grid, provenance = _read_npy(features, mask, label, names_path, source_image)
        return self._cluster(matrix, names, roi, grid, out_dir, provenance)

    def from_image(self, image, mask, out_dir, *, label=1):
        """Cluster the 19 voxel maps and native CT intensity within the adrenal mask."""
        image, mask = _image(image), _image(mask)
        _check_geometry(mask, _geometry(image), "CT and adrenal mask")
        roi = _roi(mask, label)
        if self.voxel_yaml is None:
            raise ValueError("The original config19.yaml must be supplied for extraction from CT.")
        if self.extractor is None:
            self.extractor, self.voxel_yaml_sha256 = _voxel_extractor(
                self.voxel_yaml, self.reference.get("voxel_yaml_sha256")
            )
        matrix, names, provenance = _ct_features(image, mask, roi, self.extractor, self.voxel_yaml_sha256)
        if names != self.reference["feature_names"]:
            raise ValueError("CT voxel-map channels differ in names/order from the frozen reference. "
                             "Check the original config19.yaml. Expected %s, extracted %s."
                             % (self.reference["feature_names"], names))
        return self._cluster(matrix, names, roi, mask, out_dir, provenance)


def _voxel_extractor(voxel_yaml, expected_sha=None):
    voxel_yaml = Path(voxel_yaml)
    if not voxel_yaml.is_file():
        raise FileNotFoundError("Original voxel-map config not found: %s." % voxel_yaml)
    from radiomics import featureextractor

    digest = _sha256(voxel_yaml)
    if expected_sha not in (None, digest):
        raise ValueError("Voxel extraction YAML fingerprint differs from the habitat reference.")
    extractor = featureextractor.RadiomicsFeatureExtractor(str(voxel_yaml))
    extractor.settings.update({"label": 1, "kernelRadius": 2,
                               "maskedKernel": False, "normalize": False})
    return extractor, digest


def _ct_features(image, mask, roi, extractor, yaml_hash):
    import radiomics

    image = sitk.Cast(image, sitk.sitkFloat32)
    if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError("CT contains nonfinite values.")
    roi_image = sitk.GetImageFromArray(roi.astype(np.uint8))
    roi_image.CopyInformation(mask)
    values = extractor.execute(image, roi_image, voxelBased=True)
    names = sorted(name for name, value in values.items() if isinstance(value, sitk.Image))
    if tuple(names) != RADIOMICS_CHANNELS:
        raise ValueError("Voxel map names differ from the 19 channels selected in config19.yaml.")
    matrix = np.empty((int(roi.sum()), FEATURE_COUNT), dtype=np.float32)
    replaced = {}
    for channel, name in enumerate(names):
        # Restore cropped voxel maps exactly as the legacy dense generator did.
        full = sitk.Resample(values.pop(name), image, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkNearestNeighbor, 0.0, sitk.sitkFloat32)
        selected = sitk.GetArrayViewFromImage(full)[roi]
        replaced[name] = int(np.count_nonzero(~np.isfinite(selected)))
        matrix[:, channel] = np.nan_to_num(selected, nan=0.0, posinf=0.0, neginf=0.0)
    matrix[:, -1] = sitk.GetArrayViewFromImage(image)[roi]
    return matrix, list(HABITAT_CHANNELS), {
        "mode": "ct_voxel_maps", "geometry_verification": "ct_mask_grid",
        "voxel_yaml_sha256": yaml_hash, "pyradiomics_version": radiomics.__version__,
        "nonfinite_roi_values_replaced_per_feature": replaced,
        "kernel_radius": 2, "masked_kernel": False, "normalize": False,
        "intensity_source": "same_grid_CT_float32", "clustering_channels": FEATURE_COUNT,
    }


def _reference_case(args):
    anchor_path = args.anchor_habitats
    if args.second_anchor_habitats:
        raise ValueError("Each adrenal gland requires its own within-ROI minimum, range and reference. "
                         "Build the left and right references separately.")
    anchor = anchor_roi = None
    if anchor_path:
        anchor, anchor_roi = _anchor_partition(anchor_path)
    mask = args.mask
    label = args.mask_label
    if mask is None and anchor is not None:
        mask = sitk.Cast(anchor != 0, sitk.sitkUInt8)
        label = 1
    if mask is None:
        raise ValueError("Supply the original adrenal mask or an original H1/H2/H3 labelmap.")
    if args.features:
        matrix, names, roi, mask, provenance = _read_npy(args.features, mask, label,
                                                        args.feature_names, args.image)
    else:
        if not args.image or not args.voxel_yaml:
            raise ValueError("Supply the original anchor CT and config19.yaml, or a saved 20-channel NPY.")
        if args.feature_names:
            raise ValueError("--feature-names only applies to precomputed NPY files.")
        image, mask = _image(args.image), _image(mask)
        _check_geometry(mask, _geometry(image), "CT and adrenal mask")
        roi = _roi(mask, label)
        extractor, config_sha = _voxel_extractor(args.voxel_yaml)
        matrix, names, provenance = _ct_features(image, mask, roi, extractor, config_sha)
        provenance["source_image_sha256"] = _sha256(args.image)
    old_labels = None
    if anchor is not None:
        _check_geometry(anchor, _geometry(mask), "Historical anchor and reference ROI")
        if not np.array_equal(anchor_roi, roi):
            raise ValueError("Historical H1/H2/H3 labels must exactly partition the provided adrenal ROI.")
        old_labels = sitk.GetArrayViewFromImage(anchor)[roi]
        provenance["partition_scope"] = "single_supplied_labeled_roi"
    return matrix, names, old_labels, provenance


def _make_reference(args):
    matrix, names, old_labels, provenance = _reference_case(args)
    ref, _ = build_reference(matrix, names, args.scaling, args.seed, args.n_init, anchor_habitats=old_labels)
    if args.voxel_yaml:
        config_sha = _sha256(args.voxel_yaml)
        if provenance.get("voxel_yaml_sha256") not in (None, config_sha):
            raise ValueError("Supplied voxel YAML differs from the reference NPY completion record.")
        ref["voxel_yaml_sha256"] = config_sha
    elif "voxel_yaml_sha256" in provenance:
        ref["voxel_yaml_sha256"] = provenance["voxel_yaml_sha256"]
    else:
        raise ValueError("Supply --voxel-yaml or an extraction record with its hash to freeze the reference.")
    ref["anchor_provenance"] = provenance
    if getattr(args, "side", None):
        ref["anchor_side"] = args.side
    if args.anchor_habitats:
        ref["legacy_anchor_sha256"] = _sha256(args.anchor_habitats)
        ref["anchor_voxel_count_per_habitat"] = {"H%d" % h: int((old_labels == h).sum())
                                                 for h in (1, 2, 3)}
    _check_reference_structure(ref)
    output = Path(args.reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, ref)
    print(output)


def write_anchor_mask(anchor_path, output_path):
    """Save the foreground union of a validated historical 0/1/2/3 labelmap."""
    anchor, _ = _anchor_partition(anchor_path)
    output = Path(output_path)
    if not output.name.endswith(".nii.gz"):
        raise ValueError("Binary anchor mask output must end in .nii.gz.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".anchor-", dir=output.parent) as scratch:
        stage = Path(scratch) / "mask.nii.gz"
        sitk.WriteImage(sitk.Cast(anchor != 0, sitk.sitkUInt8), str(stage), True)
        os.link(stage, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("make-reference", "apply-npy"):
        sub = subparsers.add_parser(command)
        required = command == "apply-npy"
        sub.add_argument("--features", required=required, help="ZYX×20 dense float32 .npy; verified legacy maps can be migrated with --image")
        sub.add_argument("--feature-names", help="Voxel maps in locked order followed by ct_voxel_intensity")
        sub.add_argument("--mask", required=required, help="Original adrenal mask. Can use the labeled anchor union when building a reference.")
        sub.add_argument("--mask-label", default=1, type=int)
        sub.add_argument("--image", help="Optional original CT used to make the NPY")
        sub.add_argument("--reference", required=True, help="Path to the frozen 20-channel reference JSON")
    build = subparsers.choices["make-reference"]
    build.add_argument("--side", choices=("left", "right"), help="Record the anatomical side to validate reference assignment.")
    anchor = build.add_mutually_exclusive_group(required=True)
    anchor.add_argument("--anchor-habitats", help="Original anchor grid with 1=H1, 2=H2, 3=H3")
    build.add_argument("--second-anchor-habitats",
                       help=argparse.SUPPRESS)
    anchor.add_argument("--new-reference", action="store_true",
                        help="Define new labels. This does not restore the original trained-model habitat identities.")
    build.add_argument("--scaling", choices=("within-roi-minmax",), default="within-roi-minmax")
    build.add_argument("--seed", required=True, type=int)
    build.add_argument("--n-init", required=True, type=int)
    build.add_argument("--voxel-yaml", help="Original config19.yaml, required when extracting anchor voxel maps from CT")
    subparsers.choices["apply-npy"].add_argument("--output-dir", required=True)
    mask = subparsers.add_parser("make-anchor-mask", help="Write a binary union of historical H1/H2/H3 labels.")
    mask.add_argument("--anchor-habitats", required=True, help="Original anchor grid with 1=H1, 2=H2, 3=H3")
    mask.add_argument("--output", required=True, help="New binary mask ending in .nii.gz")
    args = parser.parse_args()
    if args.command == "make-reference":
        _make_reference(args)
    elif args.command == "make-anchor-mask":
        print(write_anchor_mask(args.anchor_habitats, args.output))
    else:
        HabitatProcessor(None, args.reference).from_npy(args.features, args.mask, args.output_dir,
            names_path=args.feature_names, label=args.mask_label, source_image=args.image)
        print(args.output_dir)


if __name__ == "__main__":
    main()
