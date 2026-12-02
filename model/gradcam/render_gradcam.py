#!/usr/bin/env python3
"""Paired signed Grad-CAM figures: blue negative, red positive, no ReLU."""
import html
from pathlib import Path

import numpy as np
from render_shared import (_deps, _write_json, _plane, _plane_extent, _plane_center,
                           _audit_panels, _rotation)

PLOTLY_SCALE = [[0., '#0055ff'], [.5, '#ffffff'], [1., '#ff1515']]
SIGNED_SUFFIXES = ['_triplanar_signed_GradCAM.png', '_triplanar_signed_GradCAM.pdf',
    '_triplanar_signed_GradCAM.svg', '_volume_signed_GradCAM.png',
    '_volume_signed_GradCAM.pdf', '_volume_signed_GradCAM_interactive.html']


def validate_limit(colour_limit):
    value = float(colour_limit)
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Signed Grad-CAM colour limit must be positive and finite')
    return value


def palette(colour_limit):
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    limit = validate_limit(colour_limit)
    return (LinearSegmentedColormap.from_list('Signed_GradCAM_blue_white_red', PLOTLY_SCALE, N=257),
            Normalize(vmin=-limit, vmax=limit, clip=True))


def overlay_alpha(response, mask, colour_limit):
    """Identical opacity for equal positive/negative magnitudes; exact zero transparent."""
    ratio = np.clip(np.abs(response)/validate_limit(colour_limit), 0, 1)
    return np.where(mask, .88*np.sqrt(ratio), 0.)


def validate_volumes(volumes):
    """Validate and mask display copies without editing any supplied response array."""
    if set(volumes) != {'left', 'right'}:
        raise ValueError('Expected exactly left and right ROI volumes')
    result = {}
    for side in ('left', 'right'):
        item = volumes[side]
        image = np.asarray(item['image'])
        mask = np.asarray(item['mask']).astype(bool)
        response = np.asarray(item['response'])
        if image.ndim != 3 or image.shape != mask.shape or response.shape != image.shape or not mask.any():
            raise ValueError(side+': expected aligned nonempty 3D image, mask and signed response')
        if not np.isfinite(image).all() or not np.isfinite(response).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(side+': nonfinite or invalid image/response values')
        spacing = np.asarray(item['spacing'], dtype=float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError(side+': expected positive physical XYZ spacing')
        coordinates = np.argwhere(mask)
        result[side] = dict(item, image=image.astype(np.float32, copy=False), mask=mask,
            response=np.where(mask, response, 0).astype(np.float32), spacing=spacing,
            center_zyx=coordinates.mean(axis=0), lower=coordinates.min(axis=0), upper=coordinates.max(axis=0))
    return result


def title(patient_id, summary):
    prediction = 'UPA' if int(summary['predicted_label']) else 'BPA'
    return 'Sample %s | A510 | P(UPA)=%.4f | Prediction %s | CAM target %s' % (
        patient_id, summary['probability_UPA'], prediction, summary['target_name'])


def note(summary, colour_limit, scale_scope):
    target = summary['target_name']
    other = 'BPA' if target == 'UPA' else 'UPA'
    grid = ' x '.join(str(v) for v in summary.get('native_grid_zyx', ['?', '?', '?']))
    scope = {'shared_selected_cases':'shared across selected cases',
             'per_case':'shared by this case\'s left/right ROIs',
             'per-case':'shared by this case\'s left/right ROIs',
             'fixed':'fixed by user', 'fixed_explicit':'fixed by user'}.get(scale_scope,str(scale_scope).replace('_',' '))
    lines = ['Signed Grad-CAM (no ReLU) | Target: '+target+'-vs-'+other+
             ' score | Blue: negative; red: positive; zero transparent.',
             'Symmetric limit +/- %.3g a.u. (%s); native grid %s; trilinear display.' %
             (colour_limit,scope,grid),
             'Coarse layer response; colour is not probability, causal effect or functional lateralisation.']
    if summary.get('signed_response_status') == 'all_zero_signed_response':
        lines.append('All signed responses inside the ROIs are zero; no colour signal was invented.')
    return '\n'.join(lines)


def _colourbar(fig, cax, cmap, norm, colour_limit):
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import FuncFormatter
    ticks = np.linspace(-colour_limit, colour_limit, 5)
    bar = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), cax=cax, orientation='horizontal', ticks=ticks)
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:'0' if abs(v)<colour_limit*1e-8 else '%.1e' % v))
    bar.set_label('Signed Grad-CAM response (a.u.; no ReLU)', fontsize=7)
    bar.ax.tick_params(labelsize=7)
    return bar


def triplanar(volumes, output, patient_id, summary, extent_mm, colour_limit, scale_scope, plt):
    cmap,norm = palette(colour_limit)
    fig,axes = plt.subplots(4,3,figsize=(7.2,9.3),squeeze=False)
    fig.subplots_adjust(left=.10,right=.95,bottom=.16,top=.91,hspace=.15,wspace=.07)
    selected = {}
    for side_index,side in enumerate(('left','right')):
        item = volumes[side]
        indices = np.clip(np.rint(item['center_zyx']).astype(int),0,np.asarray(item['mask'].shape)-1)
        selected[side] = dict(slice_indices_zyx=indices.tolist(), rule='whole-ROI centroid; independent of CAM peaks or signs')
        hu = np.where(item['mask'],item['image']*350.-125.,-125.)
        for column,plane in enumerate(('Axial','Coronal','Sagittal')):
            image2d,mask2d,response2d = [_plane(a,indices,plane) for a in (hu,item['mask'],item['response'])]
            extent = _plane_extent(item['mask'].shape,item['spacing'],plane)
            center = _plane_center(item['center_zyx'],item['spacing'],plane)
            for overlay in (0,1):
                row = 2*side_index+overlay
                ax = axes[row,column]
                ax.set_facecolor('black')
                for spine in ax.spines.values(): spine.set_visible(False)
                ax.imshow(image2d,cmap='gray',vmin=-125,vmax=225,origin='lower',extent=extent,interpolation='nearest')
                if overlay:
                    ax.imshow(np.ma.masked_where(~mask2d,response2d),cmap=cmap,norm=norm,
                        alpha=overlay_alpha(response2d,mask2d,colour_limit),origin='lower',extent=extent,interpolation='nearest')
                if mask2d.any() and (~mask2d).any():
                    yy = np.linspace(extent[2],extent[3],mask2d.shape[0],endpoint=False)+(extent[3]-extent[2])/mask2d.shape[0]/2
                    xx = np.linspace(extent[0],extent[1],mask2d.shape[1],endpoint=False)+(extent[1]-extent[0])/mask2d.shape[1]/2
                    ax.contour(xx,yy,mask2d.astype(float),levels=[.5],colors=['#e7e7e7'],linewidths=.45)
                ax.set_xlim(center[0]-extent_mm/2,center[0]+extent_mm/2)
                ax.set_ylim(center[1]-extent_mm/2,center[1]+extent_mm/2)
                ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
                if row==0: ax.set_title(plane+' (model grid)',fontsize=9,pad=6)
                if column==0: ax.set_ylabel(side.capitalize()+(' CT + CAM' if overlay else ' CT'),fontsize=9,labelpad=9)
                bx,by = center[0]-.41*extent_mm,center[1]-.40*extent_mm
                ax.plot([bx,bx+10],[by,by],color='white',lw=1.5)
                ax.text(bx+5,by+.025*extent_mm,'10 mm',color='white',ha='center',va='bottom',fontsize=6.5)
    _colourbar(fig,fig.add_axes([.23,.09,.56,.013]),cmap,norm,colour_limit)
    fig.suptitle(title(patient_id,summary),y=.975,fontsize=9)
    fig.text(.5,.94,'Signed Grad-CAM (no ReLU) | Bilateral CT window [-125, 225] HU',ha='center',fontsize=7)
    fig.text(.5,.01,note(summary,colour_limit,scale_scope),ha='center',va='bottom',fontsize=6)
    _audit_panels(fig,axes,output/'triplanar_alignment.json',4,3)
    for extension in ('png','pdf','svg'):
        fig.savefig(output/(patient_id+'_triplanar_signed_GradCAM.'+extension),dpi=300,facecolor='white')
    plt.close(fig)
    return selected


def raycast(item, extent_mm, yaw, pitch, colour_limit, pixels=192, steps=144):
    """Signed emission/absorption; equal sign magnitudes have equal opacity."""
    from scipy.ndimage import binary_erosion,map_coordinates
    colour_limit = validate_limit(colour_limit)
    axis = np.linspace(-extent_mm/2,extent_mm/2,pixels,dtype=np.float32)
    depth = np.linspace(-.75*extent_mm,.75*extent_mm,steps,dtype=np.float32)
    xx,yy = np.meshgrid(axis,axis)
    rotation = _rotation(yaw,pitch)
    occupancy = item['mask'].astype(np.float32)
    shell = (item['mask'] & ~binary_erosion(item['mask'])).astype(np.float32)
    rgb = np.zeros((pixels,pixels,3),np.float32)
    transmission = np.ones((pixels,pixels),np.float32)
    step_mm = float(depth[1]-depth[0]); cmap,norm = palette(colour_limit)
    for zz in depth:
        camera = np.stack([xx,yy,np.full_like(xx,zz)])
        world = np.einsum('ij,jhw->ihw',rotation.T,camera)
        coordinates = (world/item['spacing'][:,None,None]+item['center_zyx'][::-1,None,None])[::-1]
        mask = np.clip(map_coordinates(occupancy,coordinates,order=1,mode='constant',cval=0),0,1)
        envelope = np.clip(map_coordinates(shell,coordinates,order=1,mode='constant',cval=0),0,1)
        response = np.clip(map_coordinates(item['response'],coordinates,order=1,mode='constant',cval=0),-colour_limit,colour_limit)
        magnitude = np.abs(response)/colour_limit
        heat_alpha = (1-np.exp(-.6*magnitude**1.2*step_mm))*mask
        roi_alpha = 1-np.exp(-(.003*mask+.06*envelope)*step_mm)
        color = np.asarray(cmap(norm(response)))[...,:3]
        source = heat_alpha[...,None]*color+((1-heat_alpha)*roi_alpha)[...,None]*np.array([.72,.75,.79])
        alpha = 1-(1-heat_alpha)*(1-roi_alpha)
        rgb += transmission[...,None]*source
        transmission *= 1-alpha
    return np.clip(rgb+transmission[...,None],0,1)


def static_volume(volumes, output, patient_id, summary, extent_mm, colour_limit, scale_scope, plt):
    cmap,norm = palette(colour_limit); views = [(-35.,65.),(35.,65.),(115.,65.)]
    fig,axes = plt.subplots(2,3,figsize=(7.2,5.9),squeeze=False)
    fig.subplots_adjust(left=.08,right=.96,bottom=.25,top=.85,hspace=.08,wspace=.05)
    for row,side in enumerate(('left','right')):
        for column,(yaw,pitch) in enumerate(views):
            ax = axes[row,column]
            ax.imshow(raycast(volumes[side],extent_mm,yaw,pitch,colour_limit),origin='lower',interpolation='none',
                extent=(-extent_mm/2,extent_mm/2,-extent_mm/2,extent_mm/2))
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row==0: ax.set_title('View %d | yaw %g deg' % (column+1,yaw),fontsize=8)
            if column==0: ax.set_ylabel(side.capitalize()+' ROI',fontsize=9,labelpad=9)
            bx,by = -.4*extent_mm,-.4*extent_mm
            ax.plot([bx,bx+10],[by,by],color='#303943',lw=1.4)
            ax.text(bx+5,by+.025*extent_mm,'10 mm',ha='center',va='bottom',fontsize=6.5,color='#303943')
    _colourbar(fig,fig.add_axes([.23,.145,.56,.018]),cmap,norm,colour_limit)
    fig.suptitle(title(patient_id,summary),y=.975,fontsize=9)
    fig.text(.5,.915,'Signed Grad-CAM (no ReLU) | Transparent ROI + internal signed response',ha='center',fontsize=7)
    fig.text(.5,.01,note(summary,colour_limit,scale_scope),ha='center',va='bottom',fontsize=6)
    _audit_panels(fig,axes,output/'volume_alignment.json',2,3)
    for extension in ('png','pdf'):
        fig.savefig(output/(patient_id+'_volume_signed_GradCAM.'+extension),dpi=300,facecolor='white')
    plt.close(fig)
    return dict(algorithm='front-to-back signed emission/absorption ray compositing',pixels=192,steps=144,
        heat_opacity='1-exp(-0.6*(min(abs(response)/limit,1))^1.2*step_mm) times occupancy',
        roi_opacity='1-exp(-(0.003*occupancy+0.06*shell)*step_mm)',views=views,
        note='Blue/red responses at different depths can mix along a viewing ray; projected pixel colour is not a single-voxel scalar.')


def interactive(volumes, output, patient_id, summary, extent_mm, colour_limit, scale_scope, go, make_subplots):
    colour_limit = validate_limit(colour_limit)
    fig = make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],
        subplot_titles=['Left adrenal ROI','Right adrenal ROI'],horizontal_spacing=.04)
    for column,side in enumerate(('left','right'),1):
        item = volumes[side]
        lower = np.maximum(item['lower']-2,0); upper = np.minimum(item['upper']+3,item['mask'].shape)
        region = tuple(slice(int(a),int(b)) for a,b in zip(lower,upper))
        mask = item['mask'][region]; response = np.where(mask,item['response'][region],0.)
        zz,yy,xx = np.meshgrid(*(np.arange(a,b) for a,b in zip(lower,upper)),indexing='ij')
        cx,cy,cz = item['center_zyx'][::-1]; sx,sy,sz = item['spacing']
        xyz = dict(x=((xx-cx)*sx).ravel().tolist(),y=((yy-cy)*sy).ravel().tolist(),z=((zz-cz)*sz).ravel().tolist())
        fig.add_trace(go.Isosurface(**xyz,value=mask.astype(float).ravel().tolist(),isomin=.5,isomax=.5,
            surface_count=1,opacity=.07,colorscale=[[0,'#b5bdc8'],[1,'#b5bdc8']],showscale=False,
            caps=dict(x_show=False,y_show=False,z_show=False),hoverinfo='skip',name=side+' ROI'),row=1,col=column)
        fig.add_trace(go.Volume(**xyz,value=np.clip(response,-colour_limit,colour_limit).ravel().tolist(),
            customdata=response.ravel().tolist(),isomin=-colour_limit,isomax=colour_limit,cmin=-colour_limit,cmax=colour_limit,
            colorscale=PLOTLY_SCALE,opacity=.14,surface_count=25,
            opacityscale=[[0,1],[.15,.55],[.35,.15],[.5,0],[.65,.15],[.85,.55],[1,1]],
            lighting=dict(ambient=1.,diffuse=0.,specular=0.,fresnel=0.),
            caps=dict(x_show=False,y_show=False,z_show=False),showscale=column==2,
            colorbar=dict(title='Signed Grad-CAM<br>(a.u.; no ReLU)',tickvals=np.linspace(-colour_limit,colour_limit,5).tolist(),
                tickformat='.1e',thickness=14,len=.7,x=1.),
            hovertemplate='x=%{x:.1f} mm<br>y=%{y:.1f} mm<br>z=%{z:.1f} mm<br>Raw signed CAM=%{customdata:.4g}<extra></extra>',
            name=side+' signed Grad-CAM'),row=1,col=column)
    scene = dict(xaxis=dict(title='ROI-centred X (mm)',range=[-extent_mm/2,extent_mm/2]),
        yaxis=dict(title='ROI-centred Y (mm)',range=[-extent_mm/2,extent_mm/2]),
        zaxis=dict(title='ROI-centred Z (mm)',range=[-extent_mm/2,extent_mm/2]),
        aspectmode='cube',bgcolor='white',camera=dict(eye=dict(x=1.5,y=-1.8,z=1.2)))
    fig.update_layout(scene=scene,scene2=scene,template='plotly_white',showlegend=False,height=800,
        title=dict(text=html.escape(title(patient_id,summary))+
            '<br><sup>Signed Grad-CAM (no ReLU): blue negative, red positive; zero transparent.</sup>',x=.5),
        margin=dict(l=15,r=105,t=100,b=135))
    fig.add_annotation(text=html.escape(note(summary,colour_limit,scale_scope)).replace('\n','<br>'),
        x=.5,y=-.055,xref='paper',yref='paper',showarrow=False,align='center',font=dict(size=10))
    data = fig.to_plotly_json()['data']
    if len(data)!=4 or [t['type'] for t in data]!=['isosurface','volume','isosurface','volume']:
        raise RuntimeError('Expected both ROI envelopes and both signed Grad-CAM volume traces')
    if [t.get('scene') for t in data]!=['scene','scene','scene2','scene2']:
        raise RuntimeError('Expected separate left and right scenes')
    if any(len(trace.get('colorscale',[]))>256 for trace in data):
        raise RuntimeError('Plotly 3D colour scale exceeds backend 256-stop limit')
    fig.write_html(output/(patient_id+'_volume_signed_GradCAM_interactive.html'),include_plotlyjs=True,full_html=True,
        config=dict(displaylogo=False,responsive=True))
    return dict(algorithm='Plotly signed Volume plus translucent ROI Isosurface',volume_opacity=.14,
        surfaces=25,colour_nodes=len(PLOTLY_SCALE),plain_JSON_arrays=True,offline_JS_embedded=True,
        zero_opacity_at_colour_position=.5,opacity_sign_symmetric=True,
        lighting='ambient1,diffuse0,specular0,fresnel0 to retain scalar colours')


def render_case(volumes, output_dir, patient_id, summary, colour_limit, scale_scope='shared_selected_cases'):
    """Export signed paired figures using one caller-specified, symmetric raw-unit limit."""
    patient_id = str(patient_id)
    if str(summary.get('patient_id'))!=patient_id:
        raise ValueError('Patient ID mismatch between figure request and computation summary')
    if summary.get('target_name') not in ('UPA','BPA'):
        raise ValueError('Named target must be UPA or BPA')
    if summary.get('predicted_label') not in (0,1) or not 0<=float(summary['probability_UPA'])<=1:
        raise ValueError('Invalid saved model probability or predicted label')
    colour_limit = validate_limit(colour_limit)
    volumes = validate_volumes(volumes)
    output = Path(output_dir)
    if any((output/(patient_id+suffix)).exists() for suffix in SIGNED_SUFFIXES):
        raise FileExistsError('Signed figure files already exist; choose a new directory')
    plt,_,_,go,make_subplots = _deps()
    output.mkdir(parents=True,exist_ok=True)
    spans = [(v['upper']-v['lower']+1)[::-1]*v['spacing'] for v in volumes.values()]
    extent = float(max(25.,max(np.linalg.norm(v) for v in spans)+8.))
    summary = dict(summary)
    summary['signed_response_status'] = ('ok' if any(np.any(v['response'][v['mask']]!=0)
        for v in volumes.values()) else 'all_zero_signed_response')
    selections = triplanar(volumes,output,patient_id,summary,extent,colour_limit,scale_scope,plt)
    static = static_volume(volumes,output,patient_id,summary,extent,colour_limit,scale_scope,plt)
    browser = interactive(volumes,output,patient_id,summary,extent,colour_limit,scale_scope,go,make_subplots)
    clipping = {side:float(np.mean(np.abs(item['response'][item['mask']])>colour_limit)) for side,item in volumes.items()}
    settings = dict(patient_id=patient_id,target_name=summary['target_name'],method='Signed Grad-CAM (no ReLU)',
        ReLU_applied=False,colourmap=PLOTLY_SCALE,colour_range=[-colour_limit,colour_limit],
        colour_limit=colour_limit,colour_units='raw signed Grad-CAM response, arbitrary units',scale_scope=scale_scope,
        shared_left_right_scale=True,normalization='one symmetric raw-unit colour scale; no per-side rescaling',
        overlay_opacity='0.88*sqrt(min(abs(raw response)/colour_limit,1)); zero and outside ROI transparent',
        display_clipping_fraction=clipping,display_clipping_only=True,source_arrays_unchanged=True,
        native_grid_zyx=summary['native_grid_zyx'],slice_selection=selections,shared_field_of_view_mm=extent,
        ct_window_HU=[-125,225],static_volume=static,interactive_volume=browser,
        response_status=summary['signed_response_status'],coarse_layer_interpolated_not_voxel_resolution=True,
        baseline_used=False,no_IG_baseline=True,negative_blue_positive_red_relative_to_named_target=True,
        files=[patient_id+suffix for suffix in SIGNED_SUFFIXES],no_fold_comparison=True,no_occlusion=True,no_habitat=True)
    _write_json(output/'render_settings.json',settings)
    return settings
