"""Extract the 38 frozen ExtraTrees inputs from matched bilateral adrenal ROIs."""
from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Mapping

import numpy as np


FEATURE_NAMES = (
    "wavelet_HLH_firstorder_Skewness_h3_abs_diff",
    "wavelet_HHL_firstorder_Kurtosis_h3_abs_diff",
    "wavelet_LLH_glszm_GrayLevelNonUniformity_h3_abs_diff",
    "log_sigma_3_0_mm_3D_firstorder_RootMeanSquared_abs_diff",
    "square_glcm_Idn_h3_abs_diff",
    "log_sigma_2_0_mm_3D_firstorder_Skewness_abs_diff",
    "gradient_glcm_ClusterShade_h2_abs_diff",
    "wavelet_HLL_ngtdm_Coarseness_abs_diff",
    "wavelet_HLH_firstorder_10Percentile_h1_abs_diff",
    "wavelet_HLH_firstorder_90Percentile_h1_abs_diff",
    "wavelet_LLL_firstorder_Kurtosis_abs_diff",
    "exponential_glcm_Imc1_abs_diff",
    "original_shape_MinorAxisLength_h1_abs_diff",
    "log_sigma_2_0_mm_3D_firstorder_90Percentile_h2_abs_diff",
    "square_glcm_DifferenceVariance_h1_abs_diff",
    "wavelet_LHL_glcm_InverseVariance_h1_abs_diff",
    "wavelet_LLL_glszm_LargeAreaHighGrayLevelEmphasis_abs_diff",
    "exponential_glszm_SizeZoneNonUniformity_abs_diff",
    "squareroot_firstorder_RootMeanSquared_abs_diff",
    "exponential_glcm_Imc2_h2_abs_diff",
    "square_glcm_Correlation_abs_diff",
    "wavelet_HLL_firstorder_Energy_abs_diff",
    "log_sigma_1_0_mm_3D_glcm_Correlation_abs_diff",
    "log_sigma_3_0_mm_3D_firstorder_10Percentile_h2_abs_diff",
    "wavelet_HHL_glrlm_RunLengthNonUniformityNormalized_h2_abs_diff",
    "wavelet_HLL_gldm_DependenceNonUniformityNormalized_h3_abs_diff",
    "log_sigma_3_0_mm_3D_glszm_ZoneVariance_abs_diff",
    "log_sigma_3_0_mm_3D_firstorder_Maximum_h2_abs_diff",
    "original_shape_LeastAxisLength_abs_diff",
    "wavelet_LHL_gldm_DependenceNonUniformityNormalized_abs_diff",
    "log_sigma_3_0_mm_3D_glcm_Imc1_h1_abs_diff",
    "wavelet_LHL_glszm_GrayLevelNonUniformity_h3_abs_diff",
    "wavelet_HLH_glszm_LargeAreaEmphasis_h3_abs_diff",
    "wavelet_HHH_ngtdm_Contrast_h1_abs_diff",
    "square_firstorder_Skewness_abs_diff",
    "logarithm_firstorder_Median_h2_abs_diff",
    "square_glszm_SmallAreaEmphasis_abs_diff",
    "log_sigma_3_0_mm_3D_glcm_InverseVariance_h2_abs_diff",
)

_KEY_PATTERN = re.compile(
    r"(?P<transform>.+)_(?P<family>firstorder|shape|gldm|glcm|glrlm|glszm|ngtdm)"
    r"_(?P<metric>[A-Za-z0-9]+)(?:_h(?P<habitat>[123]))?_abs_diff"
)
_IMAGE_TYPES = {
    "original": "Original",
    "wavelet": "Wavelet",
    "log": "LoG",
    "square": "Square",
    "squareroot": "SquareRoot",
    "exponential": "Exponential",
    "gradient": "Gradient",
    "logarithm": "Logarithm",
}


def _extraction_plan():
    """Group locked features by corresponding ROI, transform and feature class."""
    plans = defaultdict(list)
    for name in FEATURE_NAMES:
        transform, family, metric, habitat = _KEY_PATTERN.fullmatch(name).groups()
        plans[int(habitat or 0)].append((name, transform, family, metric))
    return plans


def _make_extractor(params_path, roi_plan):
    """Keep original segment preprocessing and evaluate only requested metrics."""
    from radiomics.featureextractor import RadiomicsFeatureExtractor

    if not Path(params_path).is_file():
        raise FileNotFoundError(f"Original segment-level PyRadiomics settings are required: {params_path}")

    by_transform = defaultdict(lambda: defaultdict(list))
    image_types = set()
    for _, transform, family, metric in roi_plan:
        by_transform[transform][family].append(metric)
        if family != "shape":
            image_types.add(_IMAGE_TYPES[transform.split("_", 1)[0]])

    class SelectedExtractor(RadiomicsFeatureExtractor):
        def computeFeatures(self, image, mask, imageTypeName, **kwargs):
            chosen = by_transform.get(imageTypeName.replace("-", "_"))
            if not chosen:
                return {}
            previous = self.enabledFeatures
            try:
                self.enabledFeatures = dict(chosen)
                return super().computeFeatures(image, mask, imageTypeName, **kwargs)
            finally:
                self.enabledFeatures = previous

    extractor = SelectedExtractor(str(params_path))
    available = extractor.enabledImagetypes.copy()
    missing = image_types.difference(available)
    if missing:
        raise ValueError(
            f"Segment-level settings {params_path} omit required image types: {sorted(missing)}. "
            "Supply the original segment-level settings used for the ExtraTrees features."
        )
    expected_log_scales = {
        float(transform.split("_")[2] + "." + transform.split("_")[3])
        for transform in by_transform if transform.startswith("log_sigma_")
    }
    if expected_log_scales:
        log_scales = available["LoG"].get("sigma", extractor.settings.get("sigma", []))
        if not expected_log_scales.issubset(float(value) for value in log_scales):
            raise ValueError(
                f"Segment-level settings {params_path} omit LoG scales in mm: "
                f"required={sorted(expected_log_scales)}, available={list(log_scales)}"
            )
    extractor.disableAllImageTypes()
    for image_type, settings in available.items():
        if image_type in image_types:
            extractor.enableImageTypeByName(image_type, customArgs=settings)
    extractor.disableAllFeatures()
    shapes = by_transform.get("original", {}).get("shape")
    if shapes:
        extractor.enableFeaturesByName(shape=shapes)
    extractor.addProvenance(False)
    return extractor


def validate_extraction_settings(params_path, *, habitat_params_path=None):
    """Check original extraction settings before opening patient images."""
    for roi, plan in _extraction_plan().items():
        settings = params_path if roi == 0 or habitat_params_path is None else habitat_params_path
        _make_extractor(settings, plan)


def _expect_same_grid(image, mask, label):
    same_grid = (
        mask.GetDimension() == 3
        and mask.GetNumberOfComponentsPerPixel() == 1
        and image.GetSize() == mask.GetSize()
        and np.allclose(image.GetSpacing(), mask.GetSpacing(), rtol=0, atol=1e-5)
        and np.allclose(image.GetOrigin(), mask.GetOrigin(), rtol=0, atol=1e-4)
        and np.allclose(image.GetDirection(), mask.GetDirection(), rtol=0, atol=1e-5)
    )
    if not same_grid:
        raise ValueError(f"CT and {label} must be scalar 3D images on the same physical grid.")


def extract_radiomics_features(
    image_path,
    gland_mask_path,
    habitat_mask_path,
    *,
    params_path,
    habitat_params_path=None,
    gland_label=1,
    habitat_labels=(1, 2, 3),
) -> dict[str, float]:
    """Return one side's 38 raw values in model order, before bilateral subtraction.

    Keys use the final model names for alignment. For example a key ending in
    `_h3_abs_diff` at this stage holds the feature of this side's H3 alone.
    """
    import SimpleITK as sitk

    image = sitk.ReadImage(str(image_path))
    gland = sitk.ReadImage(str(gland_mask_path))
    habitat = sitk.ReadImage(str(habitat_mask_path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("CT must be a scalar 3D image.")
    _expect_same_grid(image, gland, "adrenal ROI")
    _expect_same_grid(image, habitat, "habitat ROI")

    h_labels = tuple(habitat_labels)
    if len(h_labels) != 3 or len(set(h_labels)) != 3 or any(label <= 0 for label in h_labels):
        raise ValueError("Specify three distinct positive mask labels for H1, H2 and H3.")
    if gland_label <= 0:
        raise ValueError("The gland ROI label must be positive.")
    gland_region = sitk.GetArrayViewFromImage(gland) == gland_label
    habitat_array = sitk.GetArrayViewFromImage(habitat)
    if not gland_region.any():
        raise ValueError(f"Adrenal ROI has no voxels with label {gland_label}.")
    if not np.array_equal(np.isin(habitat_array, h_labels), gland_region):
        raise ValueError("H1–H3 together must cover exactly the selected gland ROI.")
    if any(not np.any(habitat_array == label) for label in h_labels):
        raise ValueError("Each of H1, H2 and H3 must contain at least one voxel.")
    if np.any(habitat_array[~gland_region] != 0):
        raise ValueError("Habitat labels outside the selected gland ROI must be zero.")

    results = {}
    for roi, roi_plan in _extraction_plan().items():
        settings = params_path if roi == 0 or habitat_params_path is None else habitat_params_path
        extractor = _make_extractor(settings, roi_plan)
        roi_image, label = (gland, gland_label) if roi == 0 else (habitat, h_labels[roi - 1])
        try:
            extracted = extractor.execute(image, roi_image, label=label, voxelBased=False)
        except Exception as error:
            region = "whole gland" if roi == 0 else f"H{roi}"
            raise ValueError(f"PyRadiomics extraction failed for {region}: {error}") from error
        by_name = {key.replace("-", "_"): value for key, value in extracted.items()}
        for name, transform, family, metric in roi_plan:
            extracted_name = f"{transform}_{family}_{metric}"
            if extracted_name not in by_name:
                raise ValueError(f"PyRadiomics did not return {name}. Check segment-level settings and ROI size.")
            value = float(by_name[extracted_name])
            if not math.isfinite(value):
                raise ValueError(f"PyRadiomics returned a non-finite value for {name}.")
            results[name] = value

    return {name: results[name] for name in FEATURE_NAMES}


def load_training_scaler(scaler_csv) -> dict[str, tuple[float, float]]:
    """Read original split 160 training moments without fitting replacement values."""
    path = Path(scaler_csv)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing original split 160 selected-feature scaler: {path}. "
            "Locate split_160_final_norm_info.csv from the original training run."
        )
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        required = {"feature", "train_mean", "train_std"}
        if not required.issubset(headers) or len(set(headers)) != len(headers):
            raise ValueError(f"Invalid scaler columns in {path}. Required: {sorted(required)}.")
        has_ddof = "std_ddof" in headers
        values, ddofs = {}, set()
        for row in reader:
            name = row["feature"]
            if name in values:
                raise ValueError(f"Scaler contains duplicate feature {name}.")
            try:
                mean, std = float(row["train_mean"]), float(row["train_std"])
                ddof = float(row["std_ddof"]) if has_ddof else None
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid training scaler values for {name}.") from error
            if not math.isfinite(mean) or not math.isfinite(std) or std <= 0 or ddof not in (0, 1, None):
                raise ValueError(f"Invalid training scaler values for {name}.")
            values[name] = (mean, std)
            ddofs.add(ddof)
    if set(values) != set(FEATURE_NAMES) or len(ddofs) != 1:
        raise ValueError("The frozen scaler needs the final 38 feature names and consistent std_ddof if supplied.")
    return {name: values[name] for name in FEATURE_NAMES}


def combine_and_standardize(
    left: Mapping[str, float],
    right: Mapping[str, float],
    scaler_csv,
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply the original transformation z = (abs(L - R) - train_mean) / train_std."""
    scaler = load_training_scaler(scaler_csv)
    if set(left) != set(FEATURE_NAMES) or set(right) != set(FEATURE_NAMES):
        raise ValueError("Both sides must contain all 38 locked raw radiomics features.")
    raw, standardized = {}, {}
    for name in FEATURE_NAMES:
        delta = abs(float(left[name]) - float(right[name]))
        mean, std = scaler[name]
        z = (delta - mean) / std
        if not math.isfinite(delta) or not math.isfinite(z):
            raise ValueError(f"Invalid bilateral value for {name}.")
        raw[name], standardized[name] = delta, z
    return raw, standardized
