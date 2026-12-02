"""Recover signed, pre-ReLU Grad-CAM from saved UPA-minus-BPA native fields."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

REQUIRED = ['summary.json','geometry.json'] + [side+'_'+kind+'.npy'
    for side in ('left','right') for kind in ('input','mask','signed_margin_native')]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def source_hashes(folder):
    return {str(p.resolve()):digest(p) for p in Path(folder).iterdir() if p.is_file()}


def verify_hashes(values):
    if any(digest(path)!=expected for path,expected in values.items()):
        raise RuntimeError('A saved source file changed while drawing')


def interpolate_signed(native, shape):
    """Trilinear interpolation with PyTorch align_corners=False coordinates."""
    from scipy.ndimage import map_coordinates
    if native.ndim!=3 or len(shape)!=3 or not np.isfinite(native).all():
        raise ValueError('Expected finite native 3D CAM')
    axes=[np.clip((np.arange(size,dtype=np.float64)+.5)*old/size-.5,0,old-1)
          for size,old in zip(shape,native.shape)]
    coords=np.asarray(np.meshgrid(*axes,indexing='ij'))
    return map_coordinates(native,coords,order=1,mode='nearest',prefilter=False).astype(np.float32)


def load_case(folder, target=None):
    folder=Path(folder).resolve()
    for name in REQUIRED:
        if not (folder/name).is_file():
            raise FileNotFoundError('Signed redraw requires original saved '+str(folder/name)+
                '; positive-only arrays cannot recover negative values.')
    original=read_json(folder/'summary.json')
    summary=dict(original)
    patient=str(summary['patient_id'])
    requested=target or str(summary.get('target_name','UPA')).lower()
    if requested not in ('upa','bpa','predicted'):
        raise ValueError('Target must be upa, bpa or predicted')
    label=int(summary['predicted_label']) if requested=='predicted' else int(requested=='upa')
    if label not in (0,1):
        raise ValueError('Invalid stored prediction label')
    sign=1. if label else -1.
    summary.update(source_target_name=original.get('target_name'),target_requested=requested,
        target_label=label,target_name='UPA' if label else 'BPA',
        target_description='logit_UPA minus logit_BPA' if label else 'logit_BPA minus logit_UPA',
        method='signed gradient-weighted class activation mapping without ReLU',
        signed_reconstruction='mean native signed UPA-BPA field, target sign, trilinear interpolation WITHOUT ReLU',
        reconstruction_backend='SciPy map_coordinates order1; align_corners=False grid; float32 output')
    geometry=read_json(folder/'geometry.json')
    volumes={}
    for side in ('left','right'):
        image=np.load(folder/(side+'_input.npy'),allow_pickle=False)
        source_mask=np.load(folder/(side+'_mask.npy'),allow_pickle=False)
        native=np.load(folder/(side+'_signed_margin_native.npy'),allow_pickle=False)
        if image.ndim!=3 or image.shape!=source_mask.shape or not np.isfinite(image).all():
            raise ValueError(side+': unaligned/nonfinite image and mask')
        if not np.isfinite(source_mask).all() or not np.isin(source_mask,[0,1]).all():
            raise ValueError(side+': invalid binary ROI mask')
        mask=source_mask.astype(bool)
        if not mask.any() or image.min()<0 or image.max()>1:
            raise ValueError(side+': invalid ROI or original normalized model input')
        if native.ndim!=3 or not np.isfinite(native).all() or min(native.shape)<1:
            raise ValueError(side+': invalid original signed native field')
        spacing=np.asarray(geometry[side]['spacing_xyz_mm'],dtype=float)
        if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
            raise ValueError(side+': invalid physical spacing')
        native_target=(native*sign).astype(np.float32)
        signed=interpolate_signed(native_target,image.shape)
        coordinates=np.argwhere(mask)
        volumes[side]=dict(image=image.astype(np.float32),mask=mask,spacing=spacing,
            response=np.where(mask,signed,0).astype(np.float32),signed_raw_unmasked=signed,
            signed_target_native=native_target,native_upa_margin=native,
            center_zyx=coordinates.mean(0),lower=coordinates.min(0),upper=coordinates.max(0),geometry=geometry[side])
    if volumes['left']['native_upa_margin'].shape!=volumes['right']['native_upa_margin'].shape:
        raise ValueError('Paired native CAM shapes differ')
    summary['native_grid_zyx']=list(volumes['left']['native_upa_margin'].shape)
    maximum=max(float(np.max(np.abs(v['response'][v['mask']]))) for v in volumes.values())
    summary['response_status']='ok' if maximum>0 else 'all_zero_signed_response'
    return dict(patient_id=patient,data_dir=folder,summary=summary,original_summary=original,
        volumes=volumes,absolute_maximum=maximum,geometry=geometry,
        runtime=read_json(folder/'runtime.json') if (folder/'runtime.json').is_file() else {})


def common_colour_limit(cases, explicit=None):
    if explicit is not None:
        value=float(explicit)
        if not np.isfinite(value) or value<=0:
            raise ValueError('Colour limit must be positive and finite')
        return value
    maximum=max(case['absolute_maximum'] for case in cases)
    # Zero fields stay zero/transparent; 1 is only a harmless display range.
    return maximum if maximum>0 else 1.


def export_derived(case, folder, limit):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    source=case['data_dir']
    for name in REQUIRED:
        if name!='summary.json':
            shutil.copyfile(str(source/name),str(folder/name))
    for name in ('runtime.json','gradcam_diagnostics.json','fold_signed_margin_native.npy','label_selection.json'):
        if (source/name).is_file():
            shutil.copyfile(str(source/name),str(folder/name))
    write_json(folder/'source_summary.json',case['original_summary'])
    for side,item in case['volumes'].items():
        normalized=np.where(item['mask'],np.clip(item['response']/limit,-1,1),0).astype(np.float32)
        for kind,value in (('native',item['signed_target_native']),('raw',item['signed_raw_unmasked']),('normalized',normalized)):
            np.save(folder/(side+'_gradcam_signed_'+kind+'.npy'),value,allow_pickle=False)
    summary=dict(case['summary'],display_symmetric_colour_limit=limit,
        display_uses_ReLU=False,source_data_dir=str(source),model_or_gradients_recomputed=False)
    write_json(folder/'summary.json',summary)
    write_json(folder/'SIGNED_RECONSTRUCTION_COMPLETE.json',dict(status='complete',patient_id=case['patient_id'],
        gradients_recomputed=False,source_data_dir=str(source)))
