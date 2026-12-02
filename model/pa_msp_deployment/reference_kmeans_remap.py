#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference-based K=3 label alignment; not a verified Onekey reimplementation."""
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np

FORMAT = "pa_msp_habitat_20_minmax_v3"
SCALING = "within-roi-minmax"
CT_INTENSITY_NAME = "ct_voxel_intensity"
RADIOMICS_CHANNELS = (
    "original_firstorder_Entropy", "original_firstorder_MeanAbsoluteDeviation",
    "original_firstorder_Median", "original_glcm_DifferenceAverage",
    "original_glcm_DifferenceEntropy", "original_glcm_DifferenceVariance",
    "original_glcm_Imc1", "original_glcm_Imc2", "original_glcm_InverseVariance",
    "original_glcm_JointEnergy", "original_glcm_JointEntropy", "original_glcm_SumEntropy",
    "original_glrlm_LongRunEmphasis", "original_glrlm_RunEntropy", "original_glrlm_RunVariance",
    "original_glszm_SizeZoneNonUniformityNormalized", "original_glszm_SmallAreaHighGrayLevelEmphasis",
    "original_ngtdm_Contrast", "original_ngtdm_Strength",
)
HABITAT_CHANNELS = RADIOMICS_CHANNELS + (CT_INTENSITY_NAME,)


def validate_matrix(X, names):
    X = np.asarray(X, dtype=np.float64)
    names = list(names)
    if X.ndim != 2 or X.shape[1] != len(names) or not names:
        raise ValueError("Expected N x feature_count matrix matching feature_names.")
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique.")
    if len(X) < 3 or not np.isfinite(X).all():
        raise ValueError("At least 3 finite ROI feature vectors are required.")
    if len(np.unique(X, axis=0)) < 3:
        raise ValueError("Fewer than 3 distinct feature vectors; cannot create 3 habitats.")
    return X


def check_reference(ref):
    if ref.get("format") != FORMAT or ref.get("scaling") != SCALING:
        raise ValueError("Use a 20-channel PA-MSP reference rebuilt with within-ROI min-max scaling. "
                         "Legacy 19-channel and reference-zscore definitions cannot be used.")
    names = ref["feature_names"]
    if tuple(names) != HABITAT_CHANNELS:
        raise ValueError("Reference must contain the 19 ordered voxel maps followed by ct_voxel_intensity.")
    p = len(names)
    minimum, span, centers = (np.asarray(ref[key], dtype=np.float64)
                              for key in ("anchor_minimum", "anchor_range", "centers"))
    if p == 0 or len(set(names)) != p or minimum.shape != (p,) or span.shape != (p,) or centers.shape != (3, p):
        raise ValueError("Invalid reference dimensions or feature names.")
    if not all(np.isfinite(v).all() for v in (minimum, span, centers)) or (span < 0).any():
        raise ValueError("Reference centers and channel ranges must be finite, with nonnegative ranges.")
    if ((centers < 0) | (centers > 1)).any():
        raise ValueError("Min-max reference centers must lie in [0, 1].")
    if len(np.unique(centers, axis=0)) != 3:
        raise ValueError("Reference must contain 3 distinct centers.")
    return minimum, span, centers


def within_roi_minmax(matrix):
    """Scale each channel over the voxels in this one adrenal ROI; constants become zero."""
    minimum = matrix.min(axis=0)
    span = matrix.max(axis=0) - minimum
    scaled = np.divide(matrix - minimum, span, out=np.zeros_like(matrix), where=span != 0)
    return scaled, minimum, span


def fit_kmeans(X, seed, n_init):
    import sklearn
    from sklearn.cluster import KMeans
    version = tuple(int(part) for part in sklearn.__version__.split(".")[:2])
    if version < (1, 1):
        raise RuntimeError("This implementation requires scikit-learn >= 1.1 for algorithm='lloyd'. "
                           "Select a compatible environment; do not silently change the historical environment.")
    if n_init < 1:
        raise ValueError("n_init must be positive.")
    model = KMeans(n_clusters=3, random_state=seed, n_init=n_init, algorithm="lloyd")
    labels = model.fit_predict(X)
    if len(np.unique(labels)) != 3:
        raise ValueError("KMeans did not produce 3 nonempty clusters.")
    return labels, model.cluster_centers_


def build_reference(X, feature_names, scaling, seed=0, n_init=20,
                    provided_scaler=None, anchor_habitats=None):
    """The first returned label is H1, then H2/H3. No biological meaning is assigned."""
    import sklearn
    X = validate_matrix(X, feature_names)
    if scaling != SCALING or provided_scaler is not None:
        raise ValueError("PA-MSP uses within-roi-minmax independently on each gland, including the anchor.")
    Z, minimum, span = within_roi_minmax(X)
    constants = [feature_names[i] for i in np.flatnonzero(span == 0)]
    if anchor_habitats is None:
        raw_labels, centers = fit_kmeans(Z, seed, n_init)
        labels = raw_labels + 1
        source = "new_kmeans_reference_not_assumed_equal_to_old_Onekey_labels"
    else:
        labels = np.asarray(anchor_habitats)
        if labels.shape != (len(X),) or set(np.unique(labels)) != {1, 2, 3}:
            raise ValueError("Old anchor habitat labels must contain exactly H1=1,H2=2,H3=3 within ROI.")
        centers = np.vstack([Z[labels == h].mean(axis=0) for h in (1, 2, 3)])
        source = "means_from_supplied_anchor_partition_in_the_explicit_feature_space"
    ref = {"format": FORMAT, "feature_names": list(feature_names), "scaling": scaling,
           "anchor_minimum": minimum.tolist(), "anchor_range": span.tolist(), "centers": centers.tolist(),
           "constant_anchor_features": constants, "seed": int(seed), "n_init": int(n_init),
           "algorithm": "lloyd", "reference_source": source,
           "distance": "squared_euclidean", "matching": "minimum_cost_one_to_one_assignment",
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "scikit_learn": sklearn.__version__}}
    check_reference(ref)
    return ref, labels.astype(np.uint8)


def align_labels(raw_labels, centers, reference_centers):
    """mapping[a] = H label 1..3 of current raw cluster a (0..2)."""
    from scipy.optimize import linear_sum_assignment
    centers = np.asarray(centers, dtype=np.float64)
    anchors = np.asarray(reference_centers, dtype=np.float64)
    labels = np.asarray(raw_labels)
    if centers.shape != anchors.shape or centers.ndim != 2 or centers.shape[0] != 3:
        raise ValueError("Both center matrices must be 3 x feature_count.")
    if not np.isfinite(centers).all() or not np.isfinite(anchors).all():
        raise ValueError("Centers must be finite.")
    if labels.ndim != 1 or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Raw labels must be a vector of integer IDs 0,1,2.")
    cost = ((centers[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)
    rows, cols = linear_sum_assignment(cost)
    mapping = np.empty(3, dtype=np.uint8)
    mapping[rows] = cols + 1
    reordered = np.empty_like(centers)
    reordered[cols] = centers[rows]
    all_costs = sorted(float(sum(cost[a, perm[a]] for a in range(3)))
                       for perm in itertools.permutations(range(3)))
    details = {"raw_cluster_to_H": {str(a): int(mapping[a]) for a in range(3)},
               "cost_matrix_raw_rows_reference_columns": cost.tolist(),
               "selected_squared_distances": cost[rows, cols].tolist(),
               "best_total_cost": all_costs[0], "second_best_total_cost": all_costs[1],
               "assignment_cost_gap": all_costs[1] - all_costs[0],
               "centers_before_alignment": centers.tolist(), "centers_in_H1_H2_H3_order": reordered.tolist()}
    return mapping[labels.astype(np.intp)], details


def apply_reference(X, feature_names, ref):
    import sklearn
    import scipy
    X = validate_matrix(X, feature_names)
    _, _, centers = check_reference(ref)
    if list(feature_names) != ref["feature_names"]:
        raise ValueError("Feature names/order differ from the reference. Do not reorder silently.")
    Z, minimum, span = within_roi_minmax(X)
    raw_labels, current_centers = fit_kmeans(Z, ref["seed"], ref["n_init"])
    labels, details = align_labels(raw_labels, current_centers, centers)
    roundoff = np.spacing(max(abs(details["best_total_cost"]), abs(details["second_best_total_cost"]))) * 8
    if details["assignment_cost_gap"] <= roundoff:
        raise ValueError("Habitat label assignment is tied within floating-point precision.")
    details["assignment_tied_within_roundoff"] = False
    details["within_roi_minimum"] = minimum.tolist()
    details["within_roi_range"] = span.tolist()
    details["voxel_count_per_habitat"] = {"H%d" % h: int((labels == h).sum()) for h in (1, 2, 3)}
    details["runtime_versions"] = {"python": platform.python_version(), "numpy": np.__version__,
                                  "scikit_learn": sklearn.__version__, "scipy": scipy.__version__}
    details["note"] = "Labels aligned; matching cost does not prove physical/biological equivalence."
    return labels, details


def read_volume(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False), None
    import SimpleITK as sitk
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Mask/anchor habitats must be scalar 3D images.")
    return sitk.GetArrayFromImage(image), image


def case_id(path):
    name = Path(path).name
    return name[:-8] if name.endswith(".nii.npy") else Path(path).stem


def load_case(feature_path, mask_path, names_path=None, mask_label=1):
    feature_path, mask_path = Path(feature_path), Path(mask_path)
    sample = case_id(feature_path)
    names_path = Path(names_path or feature_path.parent / (sample + "_feature_names.txt"))
    names = names_path.read_text(encoding="utf-8-sig").splitlines()
    dense = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    mask, geometry = read_volume(mask_path)
    if dense.ndim != 4 or dense.shape[:3] != mask.shape or dense.shape[3] != len(names):
        raise ValueError("Expected ZYXC features and same-grid ZYX mask with matching feature names.")
    roi = mask == mask_label
    if not roi.any():
        raise ValueError("Empty ROI for the selected mask label.")
    # Never identify ROI by nonzero feature values; genuine ROI features can be zero.
    dense_shape = list(dense.shape)
    X = np.asarray(dense[roi], dtype=np.float64)
    del dense
    marker = feature_path.parent / (sample + "_complete.json")
    if marker.is_file():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta.get("status") != "complete":
            raise ValueError("Feature extraction completion record is not complete.")
        if "label" in meta.get("input", {}) and meta["input"]["label"] != mask_label:
            raise ValueError("Selected ROI label differs from the feature extraction record.")
        if "feature_names" in meta and meta["feature_names"] != names:
            raise ValueError("Feature names/order differ from the feature extraction record.")
        if "shape_zyxc" in meta and meta["shape_zyxc"] != dense_shape:
            raise ValueError("Feature shape differs from the feature extraction record.")
        expected = meta.get("input", {}).get("mask_sha256")
        if expected:
            digest = hashlib.sha256(mask_path.read_bytes()).hexdigest()
            if digest != expected:
                raise ValueError("Mask differs from the one recorded during feature extraction.")
    return X, names, roi, geometry


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def save_case_output(output_dir, sample, labels, roi, geometry, details):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    volume = np.zeros(roi.shape, dtype=np.uint8)
    volume[roi] = labels
    np.save(output_dir / (sample + "_habitats.npy"), volume, allow_pickle=False)
    if geometry is not None:
        import SimpleITK as sitk
        image = sitk.GetImageFromArray(volume)
        image.CopyInformation(geometry)
        sitk.WriteImage(image, str(output_dir / (sample + "_habitats.nii.gz")), True)
    write_json_new(output_dir / "mapping_and_qc.json", details)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("make-reference", help="Explicitly select an original/development anchor case.")
    build.add_argument("--features", required=True)
    build.add_argument("--mask", required=True)
    build.add_argument("--feature-names")
    build.add_argument("--image", help="Source CT, required to migrate a verified legacy array")
    build.add_argument("--voxel-yaml", help="Original voxel extraction configuration")
    build.add_argument("--side", choices=("left", "right"))
    build.add_argument("--mask-label", type=int, default=1)
    build.add_argument("--reference", required=True, help="New output JSON; never overwrite an old reference.")
    build.add_argument("--anchor-habitats", required=True, help="Original H1/H2/H3 map that defines label order.")
    build.add_argument("--scaling", choices=[SCALING], default=SCALING)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--n-init", type=int, default=20)
    batch = sub.add_parser("apply", help="Independently cluster each patient, then align to ONE frozen reference.")
    batch.add_argument("--feature-dir", required=True)
    batch.add_argument("--mask-dir", required=True)
    batch.add_argument("--image-dir", help="Directory of same-ID source CTs for pairing and verified legacy-array migration")
    batch.add_argument("--mask-label", type=int, default=1)
    batch.add_argument("--reference", required=True)
    batch.add_argument("--output-dir", required=True, help="A new directory, to avoid mixing results.")
    args = p.parse_args()
    if __package__:
        from . import habitat
    else:
        import habitat
    if args.command == "make-reference":
        args.second_anchor_habitats = None
        habitat._make_reference(args)
    else:
        ref_path = Path(args.reference)
        ref = habitat.load_reference(ref_path)
        feature_dir, mask_dir = Path(args.feature_dir), Path(args.mask_dir)
        if not feature_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError("Feature and mask directories must exist.")
        files = {case_id(f): f for f in sorted(feature_dir.glob("*.nii.npy"))}
        masks = {f.name[:-7]: f for f in sorted(mask_dir.glob("*.nii.gz"))}
        if not files or set(files) != set(masks):
            raise ValueError("CT-feature/mask IDs differ or no features found. missing_masks=%s extra_masks=%s"
                             % (sorted(set(files) - set(masks)), sorted(set(masks) - set(files))))
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=False)
        reference_hash = hashlib.sha256(ref_path.read_bytes()).hexdigest()
        for sample, path in files.items():
            print("Processing", sample, flush=True)
            image_path = None
            if args.image_dir:
                folder = Path(args.image_dir)
                candidates = [folder / (sample + suffix) for suffix in (".nii.gz", ".nii")]
                found = [item for item in candidates if item.is_file()]
                if len(found) != 1:
                    raise ValueError("Expected exactly one CT for " + sample)
                image_path = found[0]
            X, names, roi, grid, provenance = habitat._read_npy(path, masks[sample], args.mask_label, None, image_path)
            if (provenance.get("voxel_yaml_sha256") is not None
                    and provenance["voxel_yaml_sha256"] != ref.get("voxel_yaml_sha256")):
                raise ValueError("Voxel YAML differs from the reference.")
            labels, details = apply_reference(X, names, ref)
            details["input"] = provenance
            details.update({"reference": str(ref_path.resolve()), "reference_sha256": reference_hash,
                            "feature_path": str(path.resolve()), "mask_path": str(masks[sample].resolve())})
            save_case_output(output / sample, sample, labels, roi, grid, details)
        print("ALL DONE:", len(files), "patients. See per-case mapping_and_qc.json.")


if __name__ == "__main__":
    main()
