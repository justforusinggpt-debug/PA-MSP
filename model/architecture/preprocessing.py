"""A510 ROI preprocessing extracted from the frozen study implementation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class PreprocessConfig:
    spacing_x: float = 1.0
    spacing_y: float = 1.0
    spacing_z: float = 1.0
    roi_d: int = 64
    roi_h: int = 64
    roi_w: int = 64
    hu_min: float = -125.0
    hu_max: float = 225.0
    raw_background_value: float = 0.0
    mask_epsilon: float = 1e-6
    keep_largest_component: bool = True

    def validate(self) -> None:
        for name, value in (
            ("spacing_x", self.spacing_x),
            ("spacing_y", self.spacing_y),
            ("spacing_z", self.spacing_z),
        ):
            if not np.isfinite(value) or float(value) <= 0:
                raise ValueError("%s must be positive and finite" % name)
        for name, value in (
            ("roi_d", self.roi_d),
            ("roi_h", self.roi_h),
            ("roi_w", self.roi_w),
        ):
            if int(value) <= 0 or int(value) % 32 != 0:
                raise ValueError(
                    "%s must be positive and divisible by 32 for SwinUNETR; got %s"
                    % (name, value)
                )
        if not float(self.hu_max) > float(self.hu_min):
            raise ValueError("hu_max must be greater than hu_min")

    @property
    def target_spacing_xyz(self) -> Tuple[float, float, float]:
        return (
            float(self.spacing_x),
            float(self.spacing_y),
            float(self.spacing_z),
        )

    @property
    def target_shape_dhw(self) -> Tuple[int, int, int]:
        return (int(self.roi_d), int(self.roi_h), int(self.roi_w))

    def stable_tag(self) -> str:
        self.validate()
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]
        return (
            "sp%gx%gx%g_size%dx%dx%d_hu%g_%g_%s"
            % (
                self.spacing_x,
                self.spacing_y,
                self.spacing_z,
                self.roi_d,
                self.roi_h,
                self.roi_w,
                self.hu_min,
                self.hu_max,
                digest,
            )
        ).replace("-", "m").replace(".", "p")


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, count = ndimage.label(mask)
    if count <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, labeled, index=np.arange(1, count + 1))
    largest_label = int(np.argmax(sizes)) + 1
    return labeled == largest_label


def _bbox_from_mask(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        raise ValueError("The derived ROI mask is empty")
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    return lower.astype(int), upper.astype(int)


def _center_crop_or_pad_dhw(
    image_dhw: np.ndarray,
    mask_dhw: np.ndarray,
    output_shape: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    lower, upper = _bbox_from_mask(mask_dhw)
    bbox_shape = upper - lower + 1
    center = np.floor((lower + upper) / 2.0).astype(int)
    output = np.zeros(output_shape, dtype=np.float32)
    output_mask = np.zeros(output_shape, dtype=np.uint8)

    source_slices = []
    target_slices = []
    for axis in range(3):
        size = int(output_shape[axis])
        start = int(center[axis] - size // 2)
        end = start + size

        source_start = max(start, 0)
        source_end = min(end, image_dhw.shape[axis])
        target_start = max(-start, 0)
        target_end = target_start + max(source_end - source_start, 0)

        source_slices.append(slice(source_start, source_end))
        target_slices.append(slice(target_start, target_end))

    output[tuple(target_slices)] = image_dhw[tuple(source_slices)]
    output_mask[tuple(target_slices)] = mask_dhw[tuple(source_slices)].astype(np.uint8)

    would_crop = bool(np.any(bbox_shape > np.asarray(output_shape)))
    copied_mask_voxels = int(output_mask.sum())
    original_mask_voxels = int(mask_dhw.sum())
    lost_mask_voxels = int(max(original_mask_voxels - copied_mask_voxels, 0))

    metadata = {
        "bbox_d": int(bbox_shape[0]),
        "bbox_h": int(bbox_shape[1]),
        "bbox_w": int(bbox_shape[2]),
        "would_crop": bool(would_crop),
        "mask_voxels_before_fov": original_mask_voxels,
        "mask_voxels_after_fov": copied_mask_voxels,
        "lost_mask_voxels": lost_mask_voxels,
        "lost_mask_fraction": float(lost_mask_voxels / max(original_mask_voxels, 1)),
    }
    return output, output_mask, metadata


def preprocess_roi_only_nifti(
    image_path: Path,
    config: PreprocessConfig,
    mask_path: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Produce one [1,D,H,W] float32 tensor without shape stretching.

    Pipeline:
      canonical RAS -> spacing resampling -> ROI-centered crop/pad ->
      fixed HU clip/scale -> background=0.

    A nearest-neighbour mask is resampled in parallel and reapplied after image
    interpolation, avoiding boundary interpolation leakage into the background.
    """
    config.validate()
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError("Image not found: %s" % image_path)

    image_obj = nib.as_closest_canonical(nib.load(str(image_path)))
    image_xyz = np.asarray(image_obj.get_fdata(dtype=np.float32), dtype=np.float32)
    image_xyz = np.squeeze(image_xyz)
    if image_xyz.ndim != 3:
        raise ValueError("Expected a 3D NIfTI: %s, shape=%s" % (image_path, image_xyz.shape))
    image_xyz = np.nan_to_num(
        image_xyz,
        nan=float(config.raw_background_value),
        posinf=float(config.hu_max),
        neginf=float(config.hu_min),
    )

    source_spacing_xyz = tuple(float(x) for x in image_obj.header.get_zooms()[:3])
    if len(source_spacing_xyz) != 3 or any(
        (not np.isfinite(x) or x <= 0) for x in source_spacing_xyz
    ):
        raise ValueError(
            "Invalid source spacing for %s: %s" % (image_path, source_spacing_xyz)
        )

    if mask_path is not None:
        mask_path = Path(mask_path)
        if not mask_path.is_file():
            raise FileNotFoundError("Mask not found: %s" % mask_path)
        mask_obj = nib.as_closest_canonical(nib.load(str(mask_path)))
        mask_xyz = np.asarray(mask_obj.get_fdata(dtype=np.float32)) > 0.5
        if mask_xyz.shape != image_xyz.shape:
            raise ValueError(
                "Image/mask shape mismatch after canonical orientation: %s vs %s"
                % (image_xyz.shape, mask_xyz.shape)
            )
    else:
        mask_xyz = np.abs(image_xyz - float(config.raw_background_value)) > float(
            config.mask_epsilon
        )
        if config.keep_largest_component:
            mask_xyz = _largest_component(mask_xyz)
        mask_xyz = ndimage.binary_fill_holes(mask_xyz)

    if int(mask_xyz.sum()) < 10:
        raise ValueError(
            "Derived ROI mask has fewer than 10 voxels: %s" % image_path
        )

    original_lower, original_upper = _bbox_from_mask(mask_xyz)
    touches_source_boundary = bool(
        np.any(original_lower == 0)
        or np.any(original_upper == (np.asarray(mask_xyz.shape) - 1))
    )

    values_inside = image_xyz[mask_xyz]
    raw_stats = {
        "raw_roi_min": float(np.min(values_inside)),
        "raw_roi_p01": float(np.percentile(values_inside, 1)),
        "raw_roi_mean": float(np.mean(values_inside)),
        "raw_roi_std": float(np.std(values_inside)),
        "raw_roi_p99": float(np.percentile(values_inside, 99)),
        "raw_roi_max": float(np.max(values_inside)),
    }

    target_spacing_xyz = config.target_spacing_xyz
    zoom_factors = tuple(
        float(source_spacing_xyz[index] / target_spacing_xyz[index])
        for index in range(3)
    )

    resampled_image_xyz = ndimage.zoom(
        image_xyz,
        zoom=zoom_factors,
        order=1,
        mode="constant",
        cval=float(config.raw_background_value),
        prefilter=False,
    ).astype(np.float32)
    resampled_mask_xyz = ndimage.zoom(
        mask_xyz.astype(np.uint8),
        zoom=zoom_factors,
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    ) > 0
    if config.keep_largest_component:
        resampled_mask_xyz = _largest_component(resampled_mask_xyz)
    resampled_mask_xyz = ndimage.binary_fill_holes(resampled_mask_xyz)

    # NIfTI canonical data are XYZ. PyTorch 3D CNN expects DHW = ZYX.
    resampled_image_dhw = np.transpose(resampled_image_xyz, (2, 1, 0))
    resampled_mask_dhw = np.transpose(resampled_mask_xyz, (2, 1, 0))

    clipped = np.clip(
        resampled_image_dhw,
        float(config.hu_min),
        float(config.hu_max),
    )
    scaled = (clipped - float(config.hu_min)) / float(
        config.hu_max - config.hu_min
    )
    scaled = scaled.astype(np.float32)
    scaled[~resampled_mask_dhw] = 0.0

    fixed_image, fixed_mask, fov_metadata = _center_crop_or_pad_dhw(
        scaled,
        resampled_mask_dhw,
        config.target_shape_dhw,
    )
    fixed_image[fixed_mask == 0] = 0.0
    fixed_image = np.clip(fixed_image, 0.0, 1.0).astype(np.float32)

    metadata: Dict[str, Any] = {
        "image_path": str(image_path.resolve()),
        "mask_path": str(mask_path.resolve()) if mask_path is not None else "",
        "source_x": int(image_xyz.shape[0]),
        "source_y": int(image_xyz.shape[1]),
        "source_z": int(image_xyz.shape[2]),
        "source_spacing_x": float(source_spacing_xyz[0]),
        "source_spacing_y": float(source_spacing_xyz[1]),
        "source_spacing_z": float(source_spacing_xyz[2]),
        "resampled_x": int(resampled_image_xyz.shape[0]),
        "resampled_y": int(resampled_image_xyz.shape[1]),
        "resampled_z": int(resampled_image_xyz.shape[2]),
        "target_spacing_x": float(target_spacing_xyz[0]),
        "target_spacing_y": float(target_spacing_xyz[1]),
        "target_spacing_z": float(target_spacing_xyz[2]),
        "target_d": int(config.roi_d),
        "target_h": int(config.roi_h),
        "target_w": int(config.roi_w),
        "touches_source_boundary": bool(touches_source_boundary),
        "resampled_roi_volume_mm3": float(
            fixed_mask.sum()
            * target_spacing_xyz[0]
            * target_spacing_xyz[1]
            * target_spacing_xyz[2]
        ),
    }
    metadata.update(raw_stats)
    metadata.update(fov_metadata)

    return fixed_image[np.newaxis, ...], metadata


def prepare_a510_roi(path: Path) -> np.ndarray:
    """Return the 96³ float32 Z,Y,X volume used for one A510 inference branch."""
    config = PreprocessConfig(roi_d=96, roi_h=96, roi_w=96)
    image, metadata = preprocess_roi_only_nifti(path, config, mask_path=None)
    if metadata["would_crop"] or metadata["lost_mask_voxels"]:
        raise ValueError("The 96³ field of view would crop the ROI.")
    image = image.astype(np.float16).astype(np.float32)[0]
    if image.shape != (96, 96, 96) or not np.isfinite(image).all():
        raise ValueError("Invalid preprocessed model image.")
    return image
