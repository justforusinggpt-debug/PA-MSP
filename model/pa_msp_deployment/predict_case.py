"""PA-MSP image-to-score orchestration for one patient or a server inbox."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from fusion_score import THRESHOLD, WEIGHTS, predicted_subtype, score_modalities

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("PA_MSP_ASSETS", ROOT / "assets")).expanduser().resolve()
CLINICAL_FIELDS = ("uric_acid", "albumin_globulin_ratio", "potassium", "phosphorus")
MODALITIES = ("clinical", "radiomics", "deep_learning")
ID_COLUMNS = {"id", "patient_id", "case_id", "sample_id"}


def row_matches_case(row, id_headers, case_id):
    for header in id_headers:
        recorded = str(row.get(header, "")).strip().removesuffix(".nii.gz").removesuffix(".nii")
        if recorded != case_id:
            return False
    return True


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_write(path, values):
    Path(path).write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def locate(folder, names, required=True):
    found = [folder / name for name in names if (folder / name).is_file()]
    if len(found) > 1 or (required and not found):
        raise ValueError(f"{folder} 必须恰有一个文件：{' / '.join(names)}")
    return found[0] if found else None


def clinical_values(path, case_id=None):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = workbook["Clinical"] if "Clinical" in workbook else workbook.active
            rows = [row for row in sheet.values if any(value is not None and str(value).strip() for value in row)]
        finally:
            workbook.close()
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [row for row in csv.reader(handle) if any(value.strip() for value in row)]
    if len(rows) != 2:
        raise ValueError("临床表应包含一行列名及一行当前患者数据")
    headers = [str(value).strip() for value in rows[0]]
    if any(headers.count(name) != 1 for name in CLINICAL_FIELDS):
        raise ValueError("临床表必须包含四个字段：" + ", ".join(CLINICAL_FIELDS))
    values = dict(zip(headers, rows[1]))
    id_headers = [name for name in headers if name.casefold() in ID_COLUMNS]
    if len(id_headers) != len(set(id_headers)) or (case_id is not None and not row_matches_case(values, id_headers, case_id)):
        raise ValueError("Clinical table ID differs from the case directory or is duplicated.")
    result = {}
    for name in CLINICAL_FIELDS:
        try:
            value = float(values[name])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"缺少可用临床值：{name}") from error
        if not math.isfinite(value):
            raise ValueError(f"非有限临床值：{name}")
        result[name] = value
    return result


def verify_assets(include_shap=True):
    manifest_path = ASSETS / "asset_hashes.json"
    if sha256(manifest_path) != "c6a9336a39a4ea7c37d881f66fcdfcc2f4b63407b4267a2f485909640559324f":
        raise ValueError("Unrecognized clinical/radiomics asset manifest.")
    manifest = json_read(manifest_path)
    for name, expected in manifest.items():
        if not include_shap and name in {"shap_background.csv", "feature_names.csv"}:
            continue
        path = ASSETS / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"模型或固定变换文件缺失或校验失败：{path}")


def load_models():
    import joblib
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier
    if sklearn.__version__ != "1.6.1":
        raise ValueError(f"原 ExtraTrees/KNN 文件需 scikit-learn 1.6.1，当前是 {sklearn.__version__}")
    pack = joblib.load(ASSETS / "clinical_knn.joblib")
    if pack["feature_names"] != list(CLINICAL_FIELDS) or pack["parameters"] != {
        "scaling": "min_max", "distance": "Minkowski_3", "weights": "uniform", "k": 45
    }:
        raise ValueError("临床 KNN 输入或训练参数与最终模型记录不一致")
    radiomics = joblib.load(ASSETS / "radiomics_extratrees.pkl")
    if not isinstance(radiomics, ExtraTreesClassifier) or radiomics.random_state != 873:
        raise ValueError("影像组学模型身份与最终模型记录不一致")
    radiomics.n_jobs = 1
    return pack["estimator"], radiomics


def probability(estimator, values):
    import pandas as pd
    if list(estimator.classes_) != [0, 1] or int(estimator.n_features_in_) != len(values):
        raise ValueError("模型类别或输入维度不匹配")
    names = list(getattr(estimator, "feature_names_in_", values))
    if names != list(values):
        raise ValueError("输入顺序与原模型特征名不符")
    x = pd.DataFrame([values], columns=names)
    model_input = x if hasattr(estimator, "feature_names_in_") else x.to_numpy()
    return float(estimator.predict_proba(model_input)[0, 1]), x


def fusion(branches, lock):
    if lock["weights"] != WEIGHTS or lock["threshold"] != THRESHOLD:
        raise ValueError("模型的固定权重或阈值与最终 PA-MSP 配置不符")
    return score_modalities(**branches)


def scalar_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_expected_row(path, case_id, feature_names):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or not set(feature_names).issubset(columns):
            raise ValueError("Feature table contains duplicate headers or is missing locked features.")
        id_headers = [name for name in columns if name.strip().casefold() in ID_COLUMNS]
        rows = [row for row in reader if row_matches_case(row, id_headers, case_id)]
    if len(rows) != 1:
        raise ValueError("标准化参考表中未找到唯一的病例行")
    values = {name: float(rows[0][name]) for name in feature_names}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("特征参考表包含非有限数值")
    return values


def habitat_processors(references, voxel_yaml):
    """Verify both frozen references against their sides and voxel extraction configuration."""
    from habitat import HabitatProcessor

    if set(references) != {"left", "right"} or not all(references.values()):
        raise ValueError("Separate left and right habitat references are required.")
    yaml_sha = sha256(voxel_yaml)
    processors = {path: HabitatProcessor(voxel_yaml, path) for path in set(references.values())}
    if len({processor.reference_sha256 for processor in processors.values()}) != 2:
        raise ValueError("Provide the distinct left and right labeled references.")
    for side, path in references.items():
        ref = processors[path].reference
        if ref["reference_source"] != "means_from_supplied_anchor_partition_in_the_explicit_feature_space":
            raise ValueError("The deployed model requires references derived from the labeled anchor habitats.")
        if ref.get("anchor_side") != side:
            raise ValueError(f"The {side} reference must record anchor_side={side!r}. "
                             "Generate each reference with --side.")
        if ref.get("voxel_yaml_sha256") != yaml_sha:
            raise ValueError(f"The voxel extraction configuration differs from the {side} reference.")
    return processors


def shap_result(estimator, x, score, output):
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    sys.path.insert(0, str(ROOT.parent / "radiomics_shap"))
    from shap_core import build_explainer, select_upa_output, verify_additivity

    background = pd.read_csv(ASSETS / "shap_background.csv")
    if list(background.columns) != list(x.columns) or len(background) != 100:
        raise ValueError("SHAP 训练背景与模型的特征顺序或样本数不符")
    explainer = build_explainer(estimator, background)
    raw_values = explainer.shap_values(x, check_additivity=True, approximate=False)
    values, base = select_upa_output(raw_values, explainer.expected_value, 1, len(x.columns), estimator.classes_)
    check = verify_additivity(values, base, np.asarray([score]))
    with (ASSETS / "feature_names.csv").open(encoding="utf-8-sig", newline="") as stream:
        aliases = {row["feature_name"]: row["display_name"] for row in csv.DictReader(stream)}
    order = np.argsort(-np.abs(values[0]), kind="stable")
    rows = [{"feature": x.columns[i], "name": aliases[x.columns[i]], "standardized_value": float(x.iloc[0, i]),
             "shap_radiomics_UPA": float(values[0, i]), "shap_244_radiomics_component": float(0.4 * values[0, i])}
            for i in order]
    scalar_csv(output / "radiomics_shap.csv", list(rows[0]), rows)
    check["radiomics_background_UPA"] = float(base[0])
    json_write(output / "radiomics_shap.json", check)
    subset = rows[:12][::-1]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh([row["name"] for row in subset], [row["shap_radiomics_UPA"] for row in subset],
            color=["#a82742" if row["shap_radiomics_UPA"] >= 0 else "#256889" for row in subset])
    ax.axvline(0, color="#323232", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to radiomics UPA score")
    ax.set_title(f"Radiomics UPA score {score:.3f}  |  Training background {float(base[0]):.3f}")
    ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"radiomics_shap.{suffix}", dpi=200)
    plt.close(fig)


def run_case(case, results, args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", case.name):
        raise ValueError("病例文件夹名需使用字母、数字、点、下划线或连字符")
    output = results / case.name
    if output.exists():
        raise FileExistsError(f"结果目录已存在：{output}")
    ct = locate(case, ("ct.nii.gz", "ct.nii"))
    masks = {side: locate(case, (f"{side}_roi.nii.gz", f"{side}_roi.nii")) for side in ("left", "right")}
    dl_roi_only = {side: locate(case, (f"dl_{side}_roi_only.nii.gz", f"dl_{side}_roi_only.nii"),
                                required=False) for side in masks}
    if any(dl_roi_only.values()) and not all(dl_roi_only.values()):
        raise ValueError("历史 A510 ROI-only 输入需同时提供左右侧")
    clinical = locate(case, ("clinical.csv", "clinical.xlsx"))
    clinical_row = clinical_values(clinical, case.name)
    precomputed = locate(case, ("radiomics_raw_difference.csv",), required=False)
    historical = {side: locate(case, (f"{side}_habitats.nii.gz",), required=False) for side in masks}
    if any(historical.values()) and (precomputed or not all(historical.values())):
        raise ValueError("复核历史生境时须同时提供双侧标签图，且不能同时提供原始差值表")
    if precomputed and args.replay_reference:
        raise ValueError("图像到特征核对需要直接从图像提取特征")
    verify_assets(include_shap=not args.no_shap)
    from radiomics_features import FEATURE_NAMES, combine_and_standardize, extract_radiomics_features
    clinical_model, radiomics_model = load_models()
    lock = json_read(ASSETS / "selection_lock.json")
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{case.name}.", dir=results) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        inputs = [ct, *masks.values(), clinical, args.scaler]
        source = "frozen_reference_kmeans_and_roi_extraction"
        if precomputed:
            source = "supplied_raw_difference_table"
            inputs.append(precomputed)
            raw = read_expected_row(precomputed, case.name, FEATURE_NAMES)
            if any(value < 0 for value in raw.values()):
                raise ValueError("A precomputed bilateral absolute difference cannot be negative.")
            raw, z = combine_and_standardize(raw, dict.fromkeys(FEATURE_NAMES, 0.0), args.scaler)
        else:
            import SimpleITK as sitk
            import numpy as np

            if not args.roi_params:
                raise ValueError("图像提取需指定 --roi-params，见部署 README")
            references = {side: getattr(args, f"{side}_habitat_reference") for side in masks}
            dense = {side: locate(case, (f"{side}_features.npy",), required=False) for side in masks}
            if all(historical.values()) and any(dense.values()):
                raise ValueError("请在历史生境标签和体素特征 NPY 中选一种输入")
            if not all(historical.values()) and not all(references.values()):
                raise ValueError("为左右侧分别指定由同侧锚点生成的20维参照")
            if not all(historical.values()) and not args.voxel_params and not all(dense.values()):
                raise ValueError("生成原始体素特征需要 --voxel-params，或提供双侧特征 NPY 及通道清单")
            rad_ct = locate(case, ("radiomics_ct.nii.gz",), required=False)
            rad_masks = {side: locate(case, (f"radiomics_{side}_roi.nii.gz",), required=False) for side in masks}
            if rad_ct or any(rad_masks.values()):
                if rad_ct is None or not all(rad_masks.values()):
                    raise ValueError("如影像组学使用独立预处理网格，请提供 radiomics_ct 和该网格下的双侧 ROI")
                inputs.extend([rad_ct, *rad_masks.values()])
            else:
                rad_ct, rad_masks = ct, masks
            inputs.extend(p for p in (args.roi_params, args.habitat_roi_params) if p)
            processors = {}
            if all(historical.values()):
                source = "supplied_historical_habitats"
                inputs.extend(historical.values())
            else:
                inputs.extend(p for p in (*references.values(), args.voxel_params) if p)
                processors = habitat_processors(references, args.voxel_params)
            image = sitk.ReadImage(str(rad_ct))
            mask_images = {side: sitk.ReadImage(str(path)) for side, path in rad_masks.items()}
            for side, mask in mask_images.items():
                if (mask.GetDimension() != 3 or mask.GetNumberOfComponentsPerPixel() != 1 or
                        not image.IsSameImageGeometryAs(mask)):
                    raise ValueError(f"{side} ROI 与 CT 空间网格不一致")
            if np.any((sitk.GetArrayViewFromImage(mask_images["left"]) == 1) &
                      (sitk.GetArrayViewFromImage(mask_images["right"]) == 1)):
                raise ValueError("左右 ROI 存在重叠，需先核对双侧分割")
            features = {}
            for side in masks:
                directory = stage / "habitats" / side
                if historical[side]:
                    habitat_mask = historical[side]
                elif dense[side]:
                    names = locate(case, (f"{side}_feature_names.txt",))
                    inputs.extend([dense[side], names])
                    processors[references[side]].from_npy(dense[side], rad_masks[side], directory,
                                                         names_path=names, source_image=rad_ct)
                    habitat_mask = directory / "habitats.nii.gz"
                else:
                    processors[references[side]].from_image(image, mask_images[side], directory)
                    habitat_mask = directory / "habitats.nii.gz"
                features[side] = extract_radiomics_features(rad_ct, rad_masks[side], habitat_mask,
                    params_path=args.roi_params, habitat_params_path=args.habitat_roi_params)
            raw, z = combine_and_standardize(features["left"], features["right"], args.scaler)
            scalar_csv(stage / "radiomics_38_features.csv", ["feature", "left", "right", "abs_difference", "standardized"],
                       ({"feature": name, "left": features["left"][name], "right": features["right"][name],
                         "abs_difference": raw[name], "standardized": z[name]} for name in FEATURE_NAMES))
        if precomputed:
            scalar_csv(stage / "radiomics_38_features.csv", ["feature", "abs_difference", "standardized"],
                       ({"feature": name, "abs_difference": raw[name], "standardized": z[name]} for name in FEATURE_NAMES))
        replay = None
        if args.replay_reference:
            expected = read_expected_row(args.replay_reference, case.name, FEATURE_NAMES)
            replay_errors = {name: abs(z[name] - expected[name]) for name in FEATURE_NAMES}
            replay = {"largest_standardized_difference": max(replay_errors.values()),
                      "comparison_tolerance": args.replay_tolerance,
                      "within_tolerance": max(replay_errors.values()) <= args.replay_tolerance,
                      "error_by_feature": replay_errors}
        clinical_score, _ = probability(clinical_model, clinical_row)
        radiomics_score, x = probability(radiomics_model, z)
        dl_dir = stage / "deep_learning"
        command = [args.dl_python, str(ROOT / "deep_learning.py"),
                   "--dl-package", str(args.dl_package), "--patient-id", case.name, "--output-dir",
                   str(dl_dir), "--device", args.device, "--visuals", args.dl_visuals]
        if all(dl_roi_only.values()):
            inputs.extend(dl_roi_only.values())
            command.extend(["--left-roi-image", str(dl_roi_only["left"]),
                            "--right-roi-image", str(dl_roi_only["right"])])
        else:
            command.extend(["--ct", str(ct), "--left-mask", str(masks["left"]),
                            "--right-mask", str(masks["right"])])
        subprocess.run(command, check=True)
        branches = dict(clinical=clinical_score, radiomics=radiomics_score,
                        deep_learning=float(json_read(dl_dir / "score.json")["score_UPA"]))
        score = fusion(branches, lock)
        if args.dl_visuals != "none":
            subprocess.run([sys.executable, str(ROOT / "deep_learning.py"), "--render-existing", str(dl_dir)], check=True)
        if not args.no_shap:
            shap_result(radiomics_model, x, radiomics_score, stage)
        threshold = float(lock["threshold"])
        parity_status = "not_replayed"
        if replay is not None:
            parity_status = "case_replay_passed" if replay["within_tolerance"] else "case_replay_failed"
        result = {"patient_id": case.name, "score_UPA": score, "fixed_threshold": threshold,
                  "threshold_class": predicted_subtype(score), "branches": branches,
                  "weights": lock["weights"], "radiomics_input_source": source,
                  "imaging_pipeline_status": parity_status, "imaging_pipeline_parity": replay,
                  "inputs": {str(p): sha256(p) for p in dict.fromkeys(inputs)}}
        json_write(stage / "PA_MSP_result.json", result)
        scalar_csv(stage / "PA_MSP_score.csv",
                   ["patient_id", "score_UPA", "threshold", "threshold_class", *MODALITIES],
                   [{"patient_id": case.name, "score_UPA": score, "threshold": threshold,
                     "threshold_class": result["threshold_class"], **branches}])
        stage.rename(output)
    print(f"{case.name}  PA-MSP UPA score={score:.6f}  {output}", flush=True)
    print("PA-MSP 预测分型：" + result["threshold_class"], flush=True)


def watch(inbox, results, args):
    inbox.mkdir(parents=True, exist_ok=True)
    failed = set()
    while True:
        for folder in sorted(inbox.iterdir()):
            if (not folder.is_dir() or folder.name.startswith(".") or not (folder / "READY").is_file()
                    or (results / folder.name).exists()):
                continue
            try:
                stats = [(file.name, file.stat()) for file in folder.iterdir()]
                stamp = tuple(sorted((name, info.st_mtime_ns, info.st_size) for name, info in stats))
            except OSError:
                continue
            if (folder.name, stamp) in failed:
                continue
            try:
                run_case(folder, results, args)
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
                failed.add((folder.name, stamp))
                print(f"{folder.name}: {error}", file=sys.stderr, flush=True)
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case", type=Path)
    mode.add_argument("--watch", type=Path)
    mode.add_argument("--check-assets", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dl-package", type=Path, default=ASSETS / "a510")
    parser.add_argument("--dl-python", default=os.getenv("PA_DL_PYTHON", sys.executable))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--habitat-reference", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--left-habitat-reference", type=Path)
    parser.add_argument("--right-habitat-reference", type=Path)
    parser.add_argument("--voxel-params", type=Path, default=ROOT / "configs" / "config19.yaml")
    parser.add_argument("--roi-params", type=Path, default=ROOT / "configs" / "exampleCT.yaml")
    parser.add_argument("--habitat-roi-params", type=Path)
    parser.add_argument("--scaler", type=Path, default=ASSETS / "split160_scaler_recovered.csv")
    parser.add_argument("--replay-reference", type=Path)
    parser.add_argument("--replay-tolerance", type=float, default=1e-6)
    parser.add_argument("--dl-visuals", choices=["none", "gradcam", "ig", "both"], default="both")
    parser.add_argument("--no-shap", action="store_true")
    args = parser.parse_args()
    if args.habitat_reference:
        parser.error("The deployed model requires separate --left-habitat-reference and --right-habitat-reference.")
    if bool(args.left_habitat_reference) != bool(args.right_habitat_reference):
        parser.error("分侧参照必须同时指定左、右两份")
    if args.check_assets:
        verify_assets(include_shap=not args.no_shap)
        load_models()
        from radiomics_features import load_training_scaler, validate_extraction_settings
        load_training_scaler(args.scaler)
        if args.roi_params:
            validate_extraction_settings(args.roi_params, habitat_params_path=args.habitat_roi_params)
        if args.left_habitat_reference:
            habitat_processors({"left": args.left_habitat_reference, "right": args.right_habitat_reference},
                               args.voxel_params)
        subprocess.run([sys.executable, str(ROOT / "deep_learning.py"), "--check-assets", "--dl-package",
                        str(args.dl_package)], check=True)
        print("KNN and ExtraTrees loaded. Bundled model and preprocessing checksums passed.")
        print("A510 runtime:", args.dl_python)
        return
    if args.output_dir is None:
        parser.error("需要 --output-dir RESULTS")
    if args.replay_tolerance <= 0 or not math.isfinite(args.replay_tolerance):
        parser.error("--replay-tolerance 必须为有限正数")
    if not args.scaler.is_file():
        parser.error(f"缺少 scaler 文件：{args.scaler}")
    if args.case:
        run_case(args.case.resolve(), args.output_dir.resolve(), args)
    else:
        watch(args.watch.resolve(), args.output_dir.resolve(), args)


if __name__ == "__main__":
    main()
