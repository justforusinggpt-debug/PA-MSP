"""Fixed A510 inference and optional bilateral attribution for an unlabeled case.

Run inference in the original suprem38 environment. Run --render-existing in
the plotting environment with SciPy, Matplotlib and Plotly.
"""

import argparse
import gc
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


SIDES = ("left", "right")
HERE = Path(__file__).resolve().parent
IG_ABSOLUTE_TOLERANCE = 0.001
IG_RELATIVE_TOLERANCE = 0.02


def _tool_paths():
    sys.path.insert(0, str(HERE.parent / "gradcam"))
    sys.path.insert(0, str(HERE.parent / "ig"))


def _save_roi_only(nib, ct, masks, output):
    """Build zero-background, HU-preserving inputs for the original A510 loader."""
    import numpy as np

    source = nib.load(str(ct))
    if len(source.shape) != 3 or min(source.shape) < 2:
        raise ValueError("A510 requires a three-dimensional CT with valid spatial dimensions")
    if not np.isfinite(source.affine).all() or abs(np.linalg.det(source.affine[:3, :3])) < 1e-10:
        raise ValueError("CT has an invalid or singular affine")
    if source.header.get_xyzt_units()[0] not in ("unknown", "mm"):
        raise ValueError("CT spatial units must be millimeters")

    hu = source.get_fdata(dtype=np.float32, caching="unchanged")
    binary_masks = []
    for side, mask_path in zip(SIDES, masks):
        obj = nib.load(str(mask_path))
        if obj.shape != source.shape or not np.allclose(obj.affine, source.affine, atol=1e-4, rtol=0):
            raise ValueError(side + " mask and CT must use the same voxel grid and physical affine")
        if obj.header.get_xyzt_units()[0] not in ("unknown", "mm"):
            raise ValueError(side + " mask spatial units must be millimeters")
        mask = obj.get_fdata(dtype=np.float32, caching="unchanged")
        label = mask.max()
        if (not np.isfinite(label) or label <= 0 or mask.min() != 0
                or np.any((mask != 0) & (mask != label))):
            raise ValueError(side + " mask must contain background 0 and one positive label")
        keep = mask > 0
        if np.count_nonzero(keep) < 10 or not np.isfinite(hu[keep]).all():
            raise ValueError(side + " mask has fewer than 10 voxels or contains nonfinite CT intensities")
        if binary_masks and np.any(keep & binary_masks[0]):
            raise ValueError("Left and right adrenal masks overlap")
        binary_masks.append(keep)

    paths = []
    for side, keep in zip(SIDES, binary_masks):
        path = output / (side + "_roi_only.nii")
        header = source.header.copy()
        header.set_data_dtype(np.float32)
        header.set_slope_inter(None, None)
        image = source.__class__(np.where(keep, hu, np.float32(0)), source.affine, header=header)
        nib.save(image, str(path))
        paths.append(path)
    return paths


def _upa_probability(logits):
    margin = float(logits[1] - logits[0])
    if margin >= 0:
        return 1 / (1 + math.exp(-margin))
    equivalent = math.exp(margin)
    return equivalent / (1 + equivalent)


def _verify_inference_assets(package, model_io):
    """Check the inference subset of the existing A510 asset manifest."""
    manifest_path = package / "ASSETS_MANIFEST.json"
    if model_io.digest(manifest_path) != "cf6047c6f8a4a223ff8838e3482309dd1c164f04de068b6d9607580e4926b1dc":
        raise ValueError("Unrecognized A510 asset manifest.")
    manifest = model_io.read_json(manifest_path)["files"]
    model_path = package / "models" / "A510"
    required = ["models/A510/config.json", "models/A510/CONFIG_COMPLETE.json"]
    required += ["original_code/" + name for name in (
        "suprem_pa_core.py", "stage2_model.py", "stage2_common.py", "pipeline_utils.py")]
    required += ["models/A510/folds/fold_%d/%s" % (fold, item)
                 for fold in range(1, 6) for item in ("best_model.pth", "fold_complete.json")]
    verified = {}
    for item in required:
        path = (package / item).resolve()
        if package not in path.parents or not path.is_file():
            raise FileNotFoundError("Missing or invalid A510 asset: " + str(path))
        if item not in manifest or model_io.digest(path) != manifest[item]:
            raise ValueError("A510 asset failed its recorded SHA256: " + str(path))
        verified[item] = manifest[item]
    config = model_io.read_json(model_path / "config.json")
    completed = model_io.read_json(model_path / "CONFIG_COMPLETE.json")
    if config.get("config_id") != model_io.CONFIG_ID or config.get("seed_base") != 87334157:
        raise ValueError("The archive is not the selected A510 model")
    if completed["metrics"]["training_full_threshold"] != model_io.THRESHOLD:
        raise ValueError("The selected A510 model threshold does not match its archive")
    return config, verified


def _integrate_fold(torch, model, inputs, baselines, device, ig_core, args):
    def score(left, right):
        logits = model(left, right)
        return logits[:, 1] - logits[:, 0]

    steps = args.ig_steps
    checkpointing = False
    while True:
        cuda_memory_exhausted = False
        try:
            print("  Paired Integrated Gradients, %d steps" % steps, flush=True)
            values, report = ig_core.integrate_paired(
                score, inputs, baselines, steps,
                gradient_method="backward" if checkpointing else "autograd")
        except RuntimeError as exc:
            if device.type != "cuda" or "out of memory" not in str(exc).lower() or checkpointing:
                raise
            cuda_memory_exhausted = True
        if cuda_memory_exhausted:
            print("  CUDA memory limit reached. Retrying IG with Swin gradient checkpointing.", flush=True)
            checkpointing = True
            for module in model.encoder.modules():
                if hasattr(module, "use_checkpoint"):
                    module.use_checkpoint = True
            gc.collect()
            torch.cuda.empty_cache()
            continue
        report["numerically_converged"] = ig_core.converged(
            report, IG_ABSOLUTE_TOLERANCE, IG_RELATIVE_TOLERANCE)
        report["gradient_checkpointing"] = checkpointing
        if report["numerically_converged"] or steps >= args.ig_max_steps:
            return values, report
        del values
        steps = min(steps * 2, args.ig_max_steps)


def _save_maps(nib, folder, images, masks, geometry, model_io, extras):
    import numpy as np

    folder.mkdir()
    model_io.write_json(folder / "geometry.json", geometry)
    for index, side in enumerate(SIDES):
        arrays = {"input": images[index], "mask": masks[index].astype(np.uint8)}
        arrays.update({name: pair[index] for name, pair in extras.items()})
        for name, values in arrays.items():
            np.save(folder / (side + "_" + name + ".npy"), values, allow_pickle=False)
            if values.shape == images[index].shape:
                model_io.save_nifti(nib, folder, side, name, values, geometry[side]["affine_xyz"])


def infer(args):
    _tool_paths()
    import nibabel as nib
    import numpy as np
    import monai
    import torch
    import model_io

    if not torch.__version__.startswith("1.11.") or not monai.__version__.startswith("0.9."):
        raise RuntimeError("A510 inference uses the original suprem38 environment (PyTorch 1.11.x, MONAI 0.9.x)")
    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("Requested CPU/CUDA device is not available: " + str(device))
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError("Requested CUDA device index is not available: " + str(device))
    package = args.dl_package.resolve()
    config, assets = _verify_inference_assets(package, model_io)
    sys.path.insert(0, str(package / "original_code"))
    import suprem_pa_core as core
    from stage2_common import VERSION, config_payload
    from stage2_model import Stage2Model

    make_cam = args.visuals in ("gradcam", "both")
    make_ig = args.visuals in ("ig", "both")
    if make_cam:
        from gradcam_core import paired_gradcam
    if make_ig:
        import ig_core
    prep = core.PreprocessConfig(roi_d=96, roi_h=96, roi_w=96)

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    geometry = {}
    images, masks = [], []
    with TemporaryDirectory(prefix="a510_input_", dir=output) as temporary:
        if args.ct is None:
            source_description = "supplied_roi_only_nifti"
            files = [args.left_roi_image, args.right_roi_image]
        else:
            source_description = "ct_masked_to_zero_on_supplied_ct_grid"
            files = _save_roi_only(nib, args.ct, (args.left_mask, args.right_mask), Path(temporary))
        for side, file in zip(SIDES, files):
            image, mask, side_geometry = model_io.prepare_one(core, nib, file, prep)
            side_geometry["source_input_mode"] = source_description
            if args.ct is not None:
                side_geometry["qc"]["image_path"] = str(args.ct.resolve())
                side_geometry["declared_mask_path"] = str(getattr(args, side + "_mask").resolve())
            geometry[side] = side_geometry
            images.append(image)
            masks.append(mask)

    inputs = tuple(torch.as_tensor(image[None, None], dtype=torch.float32, device=device) for image in images)
    ig_reports, cam_reports, amp_logits, native_cams = [], [], [], []
    if make_ig:
        baselines = [ig_core.constant_roi_baseline(mask, hu=0.0) for mask in masks]
        references = tuple(torch.as_tensor(array[None, None], dtype=torch.float32, device=device)
                           for array in baselines)
        ig_total = [np.zeros_like(image, dtype=np.float64) for image in images]
    settings_reference = None
    for fold in range(1, 6):
        stem = "models/A510/folds/fold_%d/" % fold
        checkpoint = package / (stem + "best_model.pth")
        marker = model_io.read_json(package / (stem + "fold_complete.json"))
        if marker["checkpoint_sha256"] != assets[stem + "best_model.pth"]:
            raise ValueError("A510 fold marker does not match the asset manifest")
        saved = torch.load(str(checkpoint), map_location="cpu")
        if (saved.get("format_version") != VERSION or saved.get("signature") != marker["signature"]
                or int(saved["fold"]) != fold or saved["config"].get("config_id") != model_io.CONFIG_ID
                or config_payload(saved["config"]) != config_payload(config)):
            raise ValueError("A510 fold checkpoint configuration or signature does not match")
        settings = saved["training_settings"]
        if settings_reference is not None and settings != settings_reference:
            raise ValueError("A510 training settings differ between saved folds")
        settings_reference = settings
        core.set_seed(int(saved["seed"]))
        model = Stage2Model(config, checkpoint_path=None)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        del saved
        model.to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        print("A510 fold %d/5" % fold, flush=True)
        amp_enabled = device.type == "cuda" and not settings["disable_amp"]
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=amp_enabled):
            logits = model(*inputs).detach().float().cpu().numpy()
        if logits.shape != (1, 2) or not np.isfinite(logits).all():
            raise ValueError("Expected two finite A510 logits")
        amp_logits.append(logits[0].astype(np.float64))
        if make_cam:
            cam = paired_gradcam(model, *inputs, target="UPA_minus_BPA", layer_name="last_block_norm1")
            cam_reports.append(dict(cam["report"], fold=fold, checkpoint_sha256=marker["checkpoint_sha256"]))
            native_cams.append(cam["signed_cam_native"].numpy()[:, 0].astype(np.float64))
            del cam
        if make_ig:
            values, report = _integrate_fold(torch, model, inputs, references, device, ig_core, args)
            for index, value in enumerate(values):
                ig_total[index] += value.cpu().numpy()[0, 0] / 5
            ig_reports.append(dict(report, fold=fold, checkpoint_sha256=marker["checkpoint_sha256"]))
            del values
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    logit_mean = np.mean(amp_logits, axis=0)
    probability = _upa_probability(logit_mean)
    summary = dict(patient_id=args.patient_id, model="A510", config_id=model_io.CONFIG_ID,
                   score_UPA=probability, probability_UPA=probability,
                   threshold=model_io.THRESHOLD, predicted_label=int(probability >= model_io.THRESHOLD),
                   target_name="UPA", target_description="A510 five-fold mean of logit(UPA) minus logit(BPA)",
                   mean_logits_BPA_UPA=logit_mean.tolist(),
                   fold_logits_BPA_UPA=[values.tolist() for values in amp_logits],
                   forward_autocast_enabled=amp_enabled, device=str(device), input_mode=source_description,
                   attribution_precision="FP32", requested_visuals=args.visuals)
    model_io.write_json(output / "geometry.json", geometry)
    if make_cam:
        folder = output / "gradcam"
        signed_mean = np.mean(native_cams, axis=0).astype(np.float32)
        _save_maps(nib, folder, images, masks, geometry, model_io, {"signed_margin_native": signed_mean})
        from cam_data import interpolate_signed

        model_io.write_json(folder / "summary.json", summary)
        model_io.write_json(folder / "gradcam_diagnostics.json", cam_reports)
        for side, raw, mask, image in zip(SIDES, signed_mean, masks, images):
            resized = np.where(mask, interpolate_signed(raw, image.shape), 0).astype(np.float32)
            model_io.save_nifti(nib, folder, side, "gradcam_signed_raw_in_roi", resized,
                                geometry[side]["affine_xyz"])
    if make_ig:
        folder = output / "ig"
        ig_arrays = [array.astype(np.float32) for array in ig_total]
        _save_maps(nib, folder, images, masks, geometry, model_io, {"ig": ig_arrays, "baseline": baselines})
        ensemble_gap = float(np.mean([report["score_difference"] for report in ig_reports]))
        ensemble_sum = float(sum(array.sum() for array in ig_total))
        check = dict(score_difference=ensemble_gap, absolute_convergence_error=abs(ensemble_sum - ensemble_gap))
        ok = all(report["numerically_converged"] for report in ig_reports) and ig_core.converged(
            check, IG_ABSOLUTE_TOLERANCE, IG_RELATIVE_TOLERANCE)
        model_io.write_json(folder / "summary.json", dict(summary,
            baseline_description="Uniform 0 HU inside each preserved ROI with zero background",
            numeric_status="converged" if ok else "completeness_warning",
            absolute_tolerance=IG_ABSOLUTE_TOLERANCE, relative_tolerance=IG_RELATIVE_TOLERANCE,
            ensemble_attribution_sum=ensemble_sum, **check))
        model_io.write_json(folder / "ig_numerical_diagnostics.json", ig_reports)
    model_io.write_json(output / "score.json", summary)
    return summary


def _render_to_directory(output, render):
    if (output / "render_settings.json").is_file():
        return
    with TemporaryDirectory(prefix="a510_render_", dir=output.parent) as temporary:
        staging = Path(temporary) / "figures"
        render(staging)
        staging.rename(output)


def render_existing(folder):
    _tool_paths()
    import model_io

    summary = model_io.read_json(folder / "score.json")
    requested = summary["requested_visuals"]
    destinations = {}
    if requested in ("gradcam", "both"):
        from cam_data import common_colour_limit, load_case
        from render_gradcam import render_case

        case = load_case(folder / "gradcam", target="upa")
        out = folder / "gradcam" / "figures"
        _render_to_directory(out, lambda staging: render_case(
            case["volumes"], staging, summary["patient_id"], case["summary"],
            common_colour_limit([case]), scale_scope="per_case"))
        destinations["gradcam"] = out.relative_to(folder).as_posix()
    if requested in ("ig", "both"):
        from render_ig import render_all

        data = folder / "ig"
        out = data / "figures"
        _render_to_directory(out, lambda staging: render_all(
            data, staging, summary["patient_id"], model_io.read_json(data / "summary.json")))
        destinations["ig"] = out.relative_to(folder).as_posix()
    if destinations:
        model_io.write_json(folder / "figures.json", destinations)
    return destinations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct", type=Path)
    parser.add_argument("--left-mask", type=Path)
    parser.add_argument("--right-mask", type=Path)
    parser.add_argument("--left-roi-image", type=Path)
    parser.add_argument("--right-roi-image", type=Path)
    parser.add_argument("--dl-package", type=Path)
    parser.add_argument("--patient-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--visuals", choices=("none", "gradcam", "ig", "both"), default="none")
    parser.add_argument("--ig-steps", type=int, default=64)
    parser.add_argument("--ig-max-steps", type=int, default=256)
    parser.add_argument("--render-existing", type=Path)
    parser.add_argument("--check-assets", action="store_true", help="Verify the archived A510 assets without loading Torch")
    args = parser.parse_args(argv)
    raw_sources = (args.ct, args.left_mask, args.right_mask)
    paired_sources = (args.left_roi_image, args.right_roi_image)
    if args.check_assets:
        if not args.dl_package or any(raw_sources + paired_sources + (args.patient_id, args.output_dir, args.render_existing)):
            parser.error("--check-assets takes only --dl-package")
        _tool_paths()
        import model_io

        config, assets = _verify_inference_assets(args.dl_package.resolve(), model_io)
        print(json.dumps(dict(model="A510", config_id=config["config_id"], assets_verified=len(assets))))
        return
    if args.render_existing:
        if any(raw_sources + paired_sources + (args.dl_package, args.patient_id, args.output_dir)):
            parser.error("--render-existing takes a completed A510 output directory by itself")
        render_existing(args.render_existing.resolve())
        return
    if not args.patient_id or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.patient_id):
        parser.error("--patient-id must be a safe file-name identifier")
    if not (args.dl_package and args.output_dir):
        parser.error("--dl-package and --output-dir are required")
    if not ((all(raw_sources) and not any(paired_sources)) or
            (all(paired_sources) and not any(raw_sources))):
        parser.error("Supply CT plus left/right masks or two original ROI-only images")
    if not 2 <= args.ig_steps <= args.ig_max_steps:
        parser.error("Expected 2 <= --ig-steps <= --ig-max-steps")
    infer(args)


if __name__ == "__main__":
    main()
