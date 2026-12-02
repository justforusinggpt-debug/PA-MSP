"""Original A510 identity, exact input geometry and export helpers reused unchanged."""
import hashlib
import json
from pathlib import Path
import numpy as np

CONFIG_ID = 'S0108_seed87334157'
THRESHOLD = 0.4740985240258939


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8'))
    temporary.replace(path)


def verify_assets(package):
    manifest = read_json(package/'ASSETS_MANIFEST.json')
    checked = {}
    for name, expected in manifest['files'].items():
        if not (name.startswith('models/A510/') or name.startswith('original_code/')):
            continue
        path = (package/name).resolve()
        if package.resolve() not in path.parents:
            raise ValueError('Invalid asset path')
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Missing/changed A510 asset: '+str(path))
        checked[name] = expected
    required = ['models/A510/config.json', 'models/A510/CONFIG_COMPLETE.json',
                'original_code/stage2_model.py', 'original_code/suprem_pa_core.py', 'original_code/stage2_common.py']
    required += ['models/A510/folds/fold_%d/best_model.pth' % k for k in range(1, 6)]
    required += ['models/A510/folds/fold_%d/fold_complete.json' % k for k in range(1, 6)]
    if not set(required).issubset(checked):
        raise ValueError('Required checkpoint/source identities missing from asset manifest')
    config = read_json(package/'models/A510/config.json')
    complete = read_json(package/'models/A510/CONFIG_COMPLETE.json')
    if config.get('config_id') != CONFIG_ID or config.get('seed_base') != 87334157:
        raise ValueError('Wrong A510 config/seed')
    if abs(float(complete['metrics']['training_full_threshold'])-THRESHOLD) > 1e-12:
        raise ValueError('A510 original threshold mismatch')
    return config, checked


def patient_file(folder, patient_id):
    candidates = [folder/(patient_id+suffix) for suffix in ('.nii.gz', '.nii')]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError('Expected exactly one ROI file for %s in %s' % (patient_id, folder))
    return found[0]


def verified_label_info(path, patient_id):
    info = read_json(path)
    if str(info.get('patient_id')) != patient_id or info.get('actual_label') not in (0, 1):
        raise ValueError('Label selection snapshot does not match this patient')
    if not info.get('source_files'):
        raise ValueError('Label selection has no source identities')
    for name, expected in info['source_files'].items():
        if not Path(name).is_file() or digest(name) != expected:
            raise ValueError('Label source changed after preflight: '+name)
    return info


def prepare_one(core, nib, path, config):
    """Reuse the original image calculation and capture its EXACT crop mask/geometry."""
    capture = {}
    original_crop = core._center_crop_or_pad_dhw

    def capture_crop(image_dhw, mask_dhw, output_shape):
        result = original_crop(image_dhw, mask_dhw, output_shape)
        lower, upper = core._bbox_from_mask(mask_dhw)
        center = np.floor((lower+upper)/2.0).astype(int)
        capture.update(mask=result[1].astype(bool), start_zyx=center-np.asarray(output_shape)//2,
                       resampled_shape_xyz=np.asarray(mask_dhw.shape[::-1], dtype=int))
        return result

    # Single-case serial preprocessing: the original function is restored immediately.
    core._center_crop_or_pad_dhw = capture_crop
    try:
        image, metadata = core.preprocess_roi_only_nifti(path, config, mask_path=None)
    finally:
        core._center_crop_or_pad_dhw = original_crop
    if metadata.get('would_crop') or metadata.get('lost_mask_voxels', 0):
        raise ValueError('Original 96^3 FOV would crop this ROI; do not silently change model preprocessing')
    # Exactly match the original float16 cache -> float32 loader used for prediction.
    image = image.astype(np.float16).astype(np.float32)[0]
    if image.shape != (96, 96, 96) or not np.isfinite(image).all():
        raise ValueError('Invalid preprocessed model image')
    canonical = nib.as_closest_canonical(nib.load(str(path)))
    shape_in = np.asarray(np.squeeze(canonical.shape), dtype=int)
    shape_out = capture['resampled_shape_xyz']
    if len(shape_in) != 3 or np.any(shape_in < 2) or np.any(shape_out < 2):
        raise ValueError('Cannot determine valid 3D resampling geometry')
    # scipy.ndimage.zoom uses grid_mode=False: preserve actual endpoint index mapping,
    # including rounded output sizes, rather than assuming exact nominal 1-mm spacing.
    scale = (shape_in-1.0)/(shape_out-1.0)
    index_transform = np.eye(4)
    index_transform[:3, :3] = np.diag(scale)
    shift = np.eye(4)
    shift[:3, 3] = capture['start_zyx'][::-1]
    affine = canonical.affine @ index_transform @ shift
    geometry = dict(affine_xyz=affine.tolist(), spacing_xyz_mm=np.linalg.norm(affine[:3, :3], axis=0).tolist(),
        crop_start_zyx=capture['start_zyx'].tolist(), source_canonical_affine=canonical.affine.tolist(),
        source_canonical_shape=shape_in.tolist(), resampled_shape_xyz=shape_out.tolist(),
        target_nominal_spacing_xyz_mm=[1.0, 1.0, 1.0], actual_zoom_source_index_scale_xyz=scale.tolist(),
        array_axes='DHW=ZYX; NIfTI exports transpose to XYZ',
        axes_note='Model-grid orthogonal views; cropped ROIs are centered separately. 3D coordinates are local to each side.',
        qc=metadata)
    return image, capture['mask'], geometry


def save_nifti(nib, data_dir, side, name, values, affine):
    obj = nib.Nifti1Image(np.asarray(values).transpose(2, 1, 0), np.asarray(affine))
    obj.header.set_xyzt_units('mm')
    nib.save(obj, str(data_dir/(side+'_'+name+'.nii.gz')))
