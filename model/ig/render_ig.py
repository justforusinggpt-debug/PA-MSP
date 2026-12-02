#!/usr/bin/env python3
"""Render display-normalized paired ROI-only signed IG, on a -1 to 1 colourbar.

Static volumes use front-to-back emission/absorption ray compositing of the
entire 3D attribution field. The HTML contains a genuine Plotly Volume trace.
Neither renderer substitutes a scatter plot or surface colouring for volume data.
"""
import argparse
import html
import json
from pathlib import Path
import textwrap

import numpy as np

# Display transfer only. Raw signed attribution files are never rewritten.
DISPLAY_GAMMA = 0.5
OVERLAY_ALPHA = 0.90


def signed_power(values, gamma=DISPLAY_GAMMA):
    values = np.asanyarray(values)
    return np.sign(values) * np.abs(values)**gamma


def display_palette(limit=1.):
    from matplotlib.colors import FuncNorm, LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('strong_blue_white_red',
        ['#0055ff', '#ffffff', '#ff1515'], N=257)
    norm = FuncNorm((signed_power, lambda x: signed_power(x, 1./DISPLAY_GAMMA)),
                   vmin=-limit, vmax=limit, clip=True)
    return cmap, norm


def overlay_alpha(mask, attribution):
    return np.where(mask & (attribution != 0), OVERLAY_ALPHA, 0.)


def colour_ticks(limit=1.):
    # Equal colour positions under gamma=0.5, in normalized signed IG units.
    return np.array([-1., -.25, 0., .25, 1.])*limit


def colour_tick_labels():
    return ['-1', '-0.25', '0', '0.25', '1']


def normalized_display_volumes(volumes, raw_limit):
    """Create display copies without modifying raw IG or clipping before interpolation.

    Values outside [-1,1] are retained until colour/opacity transfer. Applying
    clipping here would change interpolation near a saturated value and would
    therefore alter the spatial field, rather than just its display scale.
    """
    raw_limit = float(raw_limit)
    if not np.isfinite(raw_limit) or raw_limit <= 0:
        raise ValueError('Raw IG colour limit must be finite and positive')
    normalized = {}
    for side in ('left', 'right'):
        item = dict(volumes[side])
        raw = np.asarray(item['ig'])
        if not np.isfinite(raw).all():
            raise ValueError(side+': IG must be finite')
        # Float64 avoids unnecessary rounding when dividing a small float32 IG
        # field by its raw-unit display limit. Saved originals remain unchanged.
        item['ig_raw'] = raw
        item['ig'] = raw.astype(np.float64)/raw_limit
        normalized[side] = item
    return normalized


def normalized_colourbar(fig, cax, cmap, norm, fontsize=7):
    """A plain rectangular colourbar, with no triangular extensions."""
    from matplotlib.cm import ScalarMappable
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
        orientation='horizontal', ticks=colour_ticks(), extend='neither')
    bar.set_ticklabels(colour_tick_labels())
    bar.set_label('Normalized signed IG', fontsize=fontsize)
    bar.ax.tick_params(labelsize=fontsize, colors='black', direction='out')
    bar.outline.set_visible(True)
    bar.outline.set_edgecolor('black')
    bar.outline.set_linewidth(.8)
    return bar


def plotly_colour_scale(limit):
    from matplotlib.colors import to_hex
    cmap, norm = display_palette(limit)
    # gl-mesh3d requests exactly 256 shades from its colormap dependency.
    # More than 256 control stops raises before the Volume trace can render.
    # 255 uniformly spaced stops keep exact endpoints and a white zero centre.
    positions = np.linspace(0., 1., 255)
    return [[float(p), to_hex(cmap(float(norm((2*p-1)*limit))))] for p in positions]


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _deps():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scipy.ndimage import map_coordinates, binary_erosion
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise RuntimeError('Rendering requires numpy, scipy, matplotlib and plotly in the rendering environment.') from exc
    matplotlib.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False})
    return plt, map_coordinates, binary_erosion, go, make_subplots


def _load(data_dir):
    data_dir = Path(data_dir)
    geometry = json.loads((data_dir/'geometry.json').read_text(encoding='utf-8-sig'))
    result = {}
    for side in ('left', 'right'):
        image = np.load(data_dir/(side+'_input.npy'), allow_pickle=False).astype(np.float32)
        attribution = np.load(data_dir/(side+'_ig.npy'), allow_pickle=False).astype(np.float32)
        mask = np.load(data_dir/(side+'_mask.npy'), allow_pickle=False).astype(bool)
        # The public renderer accepts DHW; tolerate a singleton channel only.
        for name, array in (('input', image), ('ig', attribution), ('mask', mask)):
            if array.ndim == 4 and array.shape[0] == 1:
                if name == 'input': image = array[0]
                elif name == 'ig': attribution = array[0]
                else: mask = array[0]
        if image.ndim != 3 or image.shape != attribution.shape or image.shape != mask.shape:
            raise ValueError(side+': input, IG and mask must share the same DHW grid')
        if not np.isfinite(image).all() or not np.isfinite(attribution).all() or not mask.any():
            raise ValueError(side+': invalid/empty volume')
        if np.min(image) < -1e-6 or np.max(image) > 1+1e-6:
            raise ValueError(side+': input must use the original fixed [0,1] HU scaling')
        info = geometry.get(side, geometry.get('sides', {}).get(side, {}))
        spacing = np.asarray(info.get('spacing_xyz_mm', [1., 1., 1.]), dtype=float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError(side+': invalid spacing_xyz_mm')
        affine = np.asarray(info.get('affine_xyz', np.diag([*spacing, 1.])), dtype=float)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError(side+': invalid affine_xyz')
        coords = np.argwhere(mask)
        center_zyx = coords.mean(axis=0)
        lower, upper = coords.min(axis=0), coords.max(axis=0)
        result[side] = dict(image=image, ig=attribution, mask=mask, spacing=spacing,
            affine=affine, center_zyx=center_zyx, lower=lower, upper=upper, geometry=info)
    return result


def shared_color_limit(volumes, percentile=99.5):
    if not 50 <= percentile <= 100:
        raise ValueError('Display percentile must be between 50 and 100')
    values = np.concatenate([np.abs(volumes[s]['ig'][volumes[s]['mask']]) for s in ('left', 'right')])
    positive = values[values > 0]
    if not len(positive):
        raise ValueError('All ROI attributions are zero; a signed colour map cannot be scaled meaningfully')
    # Percentile uses all ROI voxels. A nonzero fallback handles extremely sparse IG.
    limit = float(np.percentile(values, percentile))
    if limit <= 0:
        limit = float(positive.min())
    return limit, float(np.mean(values > limit))


def _plane(array, index, plane):
    if plane == 'Axial': return array[index[0], :, :]
    if plane == 'Coronal': return array[:, index[1], :]
    if plane == 'Sagittal': return array[:, :, index[2]]
    raise ValueError(plane)


def _plane_extent(shape, spacing, plane):
    z, y, x = shape
    sx, sy, sz = spacing
    if plane == 'Axial': return (-sx/2, (x-.5)*sx, -sy/2, (y-.5)*sy)
    if plane == 'Coronal': return (-sx/2, (x-.5)*sx, -sz/2, (z-.5)*sz)
    return (-sy/2, (y-.5)*sy, -sz/2, (z-.5)*sz)


def _plane_center(center_zyx, spacing, plane):
    z, y, x = center_zyx
    sx, sy, sz = spacing
    if plane == 'Axial': return x*sx, y*sy
    if plane == 'Coronal': return x*sx, z*sz
    return y*sy, z*sz


def _audit_panels(fig, axes, path, rows, columns):
    """Measure final rendered panel rectangles in pt; reject unintended unequal grids."""
    fig.canvas.draw()
    rectangles = []
    width, height = fig.get_size_inches()*72
    for row in range(rows):
        for column in range(columns):
            box = axes[row, column].get_position()
            rectangles.append(dict(row=row, column=column,
                left_pt=float(box.x0*width), bottom_pt=float(box.y0*height),
                width_pt=float(box.width*width), height_pt=float(box.height*height)))
    sizes = np.array([[v['width_pt'], v['height_pt']] for v in rectangles])
    delta = np.ptp(sizes, axis=0)
    if float(delta.max()) > 1.5:
        raise RuntimeError('Rendered comparable panel widths/heights differ by more than 1.5 pt')
    _write_json(path.with_name(path.stem+'_sizes.json'), dict(status='passed', measured_after_canvas_draw=True, tolerance_pt=1.5,
        max_width_difference_pt=float(delta[0]), max_height_difference_pt=float(delta[1]), rectangles=rectangles,
        exclusions=['Shared colourbar, titles and captions are not image panels.']))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig, axes=list(axes.ravel()), json_out=path,
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)


def _figure_note(summary):
    baseline = str(summary.get('baseline_description', 'See inference summary for the declared baseline.'))
    status = summary.get('numeric_status', 'not provided')
    if isinstance(status, dict):
        status = status.get('status', str(status))
    warning = '' if str(status).lower() in ('passed', 'ok', 'converged', 'not provided') else ' | Integration warning: see numerical report.'
    display = str(summary.get('display_normalization_note', ''))
    message = ('Baseline: '+baseline+' | FP32 IG target. Blue: negative / red: positive attribution '
               'relative to this baseline.'+warning)
    if display:
        message += ' | '+display
    return '\n'.join(textwrap.wrap(message, width=145))


def _display_title(patient_id, summary):
    p = summary.get('probability_UPA')
    p_text = 'not recorded' if p is None else '%.4f' % float(p)
    label = summary.get('predicted_label', '?')
    label = {0: 'BPA', 1: 'UPA', '0': 'BPA', '1': 'UPA'}.get(label, str(label))
    return 'Sample %s | A510 | UPA probability %s | Prediction %s' % (patient_id, p_text, label)


def _triplanar(volumes, output, patient_id, summary, limit, extent_mm, plt):
    from matplotlib.cm import ScalarMappable
    cmap, norm = display_palette(limit)
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 9.0), squeeze=False)
    fig.subplots_adjust(left=.09, right=.94, bottom=.13, top=.91, hspace=.15, wspace=.07)
    choices = {}
    for side_index, side in enumerate(('left', 'right')):
        item = volumes[side]
        indices = np.rint(item['center_zyx']).astype(int)
        indices = np.clip(indices, 0, np.asarray(item['mask'].shape)-1)
        choices[side] = dict(slice_indices_zyx=indices.tolist(), selection='rounded whole-ROI voxel centroid; independent of IG')
        hu = item['image']*350.-125.
        hu = np.where(item['mask'], hu, -125.)
        for column, plane in enumerate(('Axial', 'Coronal', 'Sagittal')):
            image2d, mask2d, ig2d = [_plane(a, indices, plane) for a in (hu, item['mask'], item['ig'])]
            extent = _plane_extent(item['mask'].shape, item['spacing'], plane)
            center = _plane_center(item['center_zyx'], item['spacing'], plane)
            for is_overlay in (0, 1):
                row = 2*side_index+is_overlay
                ax = axes[row, column]
                ax.set_facecolor('black')
                ax.imshow(image2d, cmap='gray', vmin=-125., vmax=225., origin='lower', extent=extent, interpolation='nearest')
                if is_overlay:
                    alpha = overlay_alpha(mask2d, ig2d)
                    ax.imshow(np.ma.masked_where(~mask2d, ig2d), cmap=cmap, norm=norm, alpha=alpha,
                        origin='lower', extent=extent, interpolation='nearest')
                if mask2d.any() and (~mask2d).any():
                    yy = np.linspace(extent[2], extent[3], mask2d.shape[0], endpoint=False)+(extent[3]-extent[2])/mask2d.shape[0]/2
                    xx = np.linspace(extent[0], extent[1], mask2d.shape[1], endpoint=False)+(extent[1]-extent[0])/mask2d.shape[1]/2
                    ax.contour(xx, yy, mask2d.astype(float), levels=[.5], colors=['#e7e7e7'], linewidths=.45)
                ax.set_xlim(center[0]-extent_mm/2, center[0]+extent_mm/2)
                ax.set_ylim(center[1]-extent_mm/2, center[1]+extent_mm/2)
                ax.set_aspect('equal')
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0: ax.set_title(plane+' (model grid)', fontsize=9, pad=6)
                if column == 0:
                    ax.set_ylabel(side.capitalize()+(' CT + IG' if is_overlay else ' CT'), fontsize=9, labelpad=9)
                bar = 10. if extent_mm >= 25 else 5.
                bx, by = center[0]-extent_mm*.41, center[1]-extent_mm*.40
                ax.plot([bx, bx+bar], [by, by], color='white', linewidth=1.5, solid_capstyle='butt')
                ax.text(bx+bar/2, by+extent_mm*.025, '%g mm' % bar, color='white', ha='center', va='bottom', fontsize=6.5)
    cax = fig.add_axes([.23, .075, .56, .013])
    normalized_colourbar(fig, cax, cmap, norm)
    fig.suptitle(_display_title(patient_id, summary), y=.975, fontsize=10)
    fig.text(.5, .94, 'ROI-centroid slices | CT [-125, 225] HU | Shared L/R scale | High-contrast display', ha='center', fontsize=7)
    fig.text(.5, .012, _figure_note(summary), ha='center', va='bottom', fontsize=6)
    _audit_panels(fig, axes, output/'triplanar_alignment.json', 4, 3)
    stem = output/(str(patient_id)+'_triplanar_IG')
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(str(stem)+'.'+suffix, dpi=300, facecolor='white')
    plt.close(fig)
    return choices


def _rotation(yaw_degrees, pitch_degrees):
    yaw, pitch = np.deg2rad([yaw_degrees, pitch_degrees])
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.]])
    rx = np.array([[1., 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    return rx @ rz


def raycast_volume(item, limit, extent_mm, yaw=-30., pitch=65., pixels=192, steps=144):
    """Orthographic 3D emission/absorption rendering; returns composited RGB.

    The fixed camera rotates the voxel field in physical-mm coordinates.
    All sampled depth slices contribute via front-to-back transmittance.
    """
    import matplotlib.pyplot as plt
    from scipy.ndimage import map_coordinates, binary_erosion
    axis = np.linspace(-extent_mm/2, extent_mm/2, pixels, dtype=np.float32)
    depth = np.linspace(-extent_mm*.75, extent_mm*.75, steps, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    rotation = _rotation(yaw, pitch)
    center_xyz = item['center_zyx'][::-1]
    spacing = item['spacing']
    occupancy = item['mask'].astype(np.float32)
    shell = (item['mask'] & ~binary_erosion(item['mask'])).astype(np.float32)
    # Kept only in the source ROI; statistics and the saved IG array are unchanged.
    values = np.where(item['mask'], item['ig'], 0.).astype(np.float32)
    rgb = np.zeros((pixels, pixels, 3), dtype=np.float32)
    transmission = np.ones((pixels, pixels), dtype=np.float32)
    step_mm = float(depth[1]-depth[0])
    cmap, norm = display_palette(limit)
    for zz in depth:
        camera = np.stack([xx, yy, np.full_like(xx, zz)])
        world = np.einsum('ij,jhw->ihw', rotation.T, camera)
        coordinates_xyz = world/spacing[:, None, None] + center_xyz[:, None, None]
        coordinates = coordinates_xyz[::-1]
        mask_sample = np.clip(map_coordinates(occupancy, coordinates, order=1, mode='constant', cval=0.), 0, 1)
        shell_sample = np.clip(map_coordinates(shell, coordinates, order=1, mode='constant', cval=0.), 0, 1)
        field = map_coordinates(values, coordinates, order=1, mode='constant', cval=0.)
        magnitude = np.clip(np.abs(field)/limit, 0., 1.)
        # Continuous opacity transfer function: no arbitrary top-k or hotspot mask.
        a_heat = (1.-np.exp(-.45*magnitude**.55*step_mm))*mask_sample
        a_roi = 1.-np.exp(-(.004*mask_sample+.07*shell_sample)*step_mm)
        heat_color = np.asarray(cmap(norm(field)))[..., :3]
        roi_color = np.array([.72, .75, .79], dtype=np.float32)
        source_premultiplied = a_heat[..., None]*heat_color + ((1-a_heat)*a_roi)[..., None]*roi_color
        alpha = 1-(1-a_heat)*(1-a_roi)
        rgb += transmission[..., None]*source_premultiplied
        transmission *= (1-alpha)
    # White background is composited after the full ray traversal.
    return np.clip(rgb+transmission[..., None], 0., 1.)


def _static_volume(volumes, output, patient_id, summary, limit, extent_mm, plt):
    from matplotlib.cm import ScalarMappable
    cmap, norm = display_palette(limit)
    views = [(-35., 65.), (35., 65.), (115., 65.)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.65), squeeze=False)
    fig.subplots_adjust(left=.075, right=.96, bottom=.20, top=.85, hspace=.08, wspace=.05)
    for row, side in enumerate(('left', 'right')):
        for column, (yaw, pitch) in enumerate(views):
            rendered = raycast_volume(volumes[side], limit, extent_mm, yaw, pitch)
            ax = axes[row, column]
            ax.imshow(rendered, origin='lower', interpolation='none', extent=(-extent_mm/2, extent_mm/2, -extent_mm/2, extent_mm/2))
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row == 0: ax.set_title('View %d | yaw %g deg' % (column+1, yaw), fontsize=8)
            if column == 0: ax.set_ylabel(side.capitalize()+' ROI', fontsize=9, labelpad=9)
            bar = 10. if extent_mm >= 25 else 5.
            bx, by = -extent_mm*.40, -extent_mm*.40
            ax.plot([bx, bx+bar], [by, by], color='#303943', lw=1.4)
            ax.text(bx+bar/2, by+extent_mm*.025, '%g mm' % bar, color='#303943', ha='center', va='bottom', fontsize=6.5)
    cax = fig.add_axes([.23, .115, .56, .018])
    normalized_colourbar(fig, cax, cmap, norm)
    fig.suptitle(_display_title(patient_id, summary), y=.975, fontsize=10)
    fig.text(.5, .915, 'Emission/absorption volume rendering | Fixed cameras | Each ROI centred independently', ha='center', fontsize=7)
    fig.text(.5, .012, _figure_note(summary), ha='center', va='bottom', fontsize=6)
    _audit_panels(fig, axes, output/'volume_alignment.json', 2, 3)
    stem = output/(str(patient_id)+'_volume_IG')
    for suffix in ('png', 'pdf'):
        fig.savefig(str(stem)+'.'+suffix, dpi=300, facecolor='white')
    plt.close(fig)
    return dict(algorithm='front-to-back emission/absorption ray compositing',
        projection='orthographic; ROI-centred local physical-mm axes', pixels=192, depth_steps=144,
        depth_length_mm=1.5*extent_mm, camera_yaw_pitch_degrees=[list(v) for v in views],
        heat_opacity='1-exp(-0.45 * min(abs(IG)/limit,1)^0.55 * step_mm), multiplied by ROI occupancy',
        roi_opacity='1-exp(-(0.004*occupancy+0.07*one-voxel-shell)*step_mm)',
        interpolation='linear for display only', shared_field_of_view_mm=extent_mm)


def _html_volume(volumes, output, patient_id, summary, limit, extent_mm, go, make_subplots):
    fig = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}, {'type': 'scene'}]],
        subplot_titles=['Left ROI', 'Right ROI'], horizontal_spacing=.035)
    cmap = plotly_colour_scale(limit)
    crops = {}
    for column, side in enumerate(('left', 'right'), 1):
        item = volumes[side]
        lower = np.maximum(item['lower']-2, 0)
        upper = np.minimum(item['upper']+3, item['mask'].shape)
        region = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))
        mask = item['mask'][region]
        field = np.where(mask, item['ig'][region], 0.)
        raw_field = np.where(mask, item.get('ig_raw', item['ig'])[region], 0.)
        zz, yy, xx = np.meshgrid(*(np.arange(a, b) for a, b in zip(lower, upper)), indexing='ij')
        center_xyz, spacing = item['center_zyx'][::-1], item['spacing']
        x, y, z = (xx-center_xyz[0])*spacing[0], (yy-center_xyz[1])*spacing[1], (zz-center_xyz[2])*spacing[2]
        xyz = dict(x=x.ravel().tolist(), y=y.ravel().tolist(), z=z.ravel().tolist())
        fig.add_trace(go.Isosurface(**xyz, value=mask.astype(float).ravel().tolist(), isomin=.5, isomax=.5,
            surface_count=1, opacity=.06, colorscale=[[0, '#b5bdc8'], [1, '#b5bdc8']], showscale=False,
            caps=dict(x_show=False, y_show=False, z_show=False), name=side.capitalize()+' ROI envelope',
            hoverinfo='skip'), row=1, col=column)
        fig.add_trace(go.Volume(**xyz, value=np.clip(field, -limit, limit).ravel().tolist(),
            isomin=-limit, isomax=limit, cmin=-limit, cmax=limit, colorscale=cmap,
            customdata=raw_field.ravel().tolist(), opacity=.32, surface_count=50,
            lighting=dict(ambient=1., diffuse=0., specular=0., fresnel=0.),
            opacityscale=[[float(p), float(abs(2*p-1)**.55)] for p in np.linspace(0, 1, 129)],
            caps=dict(x_show=False, y_show=False, z_show=False), showscale=column == 2,
            colorbar=dict(title='Normalized signed IG', thickness=14, len=.72, x=1.0,
                tickvals=colour_ticks().tolist(), ticktext=colour_tick_labels(),
                outlinecolor='black', outlinewidth=1., tickcolor='black', ticks='outside'),
            name=side.capitalize()+' internal IG volume',
            hovertemplate='x=%{x:.1f} mm<br>y=%{y:.1f} mm<br>z=%{z:.1f} mm<br>Normalized display IG=%{value:.4g}<br>Raw IG=%{customdata:.4g}<extra></extra>'), row=1, col=column)
        crops[side] = dict(start_zyx=lower.tolist(), stop_zyx=upper.tolist(),
            purpose='HTML display bounding box around the whole ROI, with two-voxel margin; all ROI voxels retained')
    scene = dict(xaxis=dict(title='ROI-centred X (mm)', range=[-extent_mm/2, extent_mm/2]),
        yaxis=dict(title='ROI-centred Y (mm)', range=[-extent_mm/2, extent_mm/2]),
        zaxis=dict(title='ROI-centred Z (mm)', range=[-extent_mm/2, extent_mm/2]),
        aspectmode='cube', bgcolor='white', camera=dict(eye=dict(x=1.5, y=-1.8, z=1.2)))
    fig.update_layout(scene=scene, scene2=scene, template='plotly_white',
        title=dict(text=html.escape(_display_title(patient_id, summary))+'<br><sup>Transparent ROI + internal signed IG; rotate/zoom each view. Blue negative, red positive.</sup>', x=.5),
        margin=dict(l=15, r=65, t=90, b=75), height=720, showlegend=False)
    fig.add_annotation(text=html.escape(_figure_note(summary)).replace('\n', '<br>'), x=.5, y=-.04,
        xref='paper', yref='paper', showarrow=False, font=dict(size=10), align='center')
    traces = fig.to_plotly_json()['data']
    if [v.get('type') for v in traces] != ['isosurface','volume','isosurface','volume']:
        raise ValueError('Expected both ROI envelopes and both IG volumes')
    if [v.get('scene') for v in traces] != ['scene','scene','scene2','scene2']:
        raise ValueError('Expected separate left/right scenes')
    if any(len(v.get('colorscale', [])) > 256 for v in traces):
        raise ValueError('Oversized Plotly 3D colour scale')
    path = output/(str(patient_id)+'_volume_IG_interactive.html')
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, config=dict(displaylogo=False, responsive=True))
    return dict(algorithm='Plotly Volume scalar-field rendering plus translucent Isosurface ROI envelope',
        offline=True, plotly_js_embedded=True, plain_JSON_arrays=True,
        colour_nodes=255, lighting='ambient1; diffuse0; specular0; fresnel0', surface_count=50, volume_opacity=.32, roi_envelope_opacity=.06,
        opacityscale='abs(2*position-1)^0.55; zero IG exactly transparent',
        hover_values='customdata retains original IG including display-saturated extrema',
        display_bounding_boxes=crops, colour_limit_shared=limit,
        colour_units='dimensionless normalized signed IG',
        coordinate_note='Each ROI is independently centred. Their actual bilateral anatomical distance is not represented.')


def render_all(data_dir, output_dir, patient_id, summary, percentile=95.,
               colour_limit=None, scale_scope='per_case_bilateral'):
    """Create only the requested triplanar IG and transparent-ROI volume figures."""
    plt, _, _, go, make_subplots = _deps()
    percentile = float(percentile)
    if not np.isfinite(percentile) or not 50 <= percentile <= 100:
        raise ValueError('Display percentile must be finite and between 50 and 100')
    raw_volumes = _load(data_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    targets = [output/(str(patient_id)+suffix) for suffix in
        ('_triplanar_IG.png', '_triplanar_IG.pdf', '_triplanar_IG.svg', '_volume_IG.png', '_volume_IG.pdf', '_volume_IG_interactive.html')]
    if any(p.exists() for p in targets):
        raise FileExistsError('Figure outputs already exist; choose a new figure directory')
    if colour_limit is None:
        raw_limit, fraction_clipped = shared_color_limit(raw_volumes, percentile)
        limit_source = 'pooled bilateral ROI absolute-IG percentile'
    else:
        raw_limit = float(colour_limit)
        if not np.isfinite(raw_limit) or raw_limit <= 0:
            raise ValueError('Raw IG colour limit must be finite and positive')
        magnitudes = np.concatenate([np.abs(raw_volumes[side]['ig'][raw_volumes[side]['mask']])
                                     for side in ('left', 'right')])
        fraction_clipped = float(np.mean(magnitudes > raw_limit))
        limit_source = 'caller-supplied raw IG limit'
    # Keep original IG arrays intact. Only the display copies are divided by L.
    # They remain unbounded until display saturation, preserving interpolation.
    volumes = normalized_display_volumes(raw_volumes, raw_limit)
    limit = 1.
    summary = dict(summary)
    summary['display_normalization_note'] = (
        'Display: IG/L; L=%.5g raw score units; gamma=0.5; %.2f%% saturated; raw IG unchanged.'
        % (raw_limit, 100*fraction_clipped))
    # A shared square FOV preserves left/right size comparisons; the full source
    # ROI is enclosed in every camera view, including its bounding-box diagonal.
    spans = [(v['upper']-v['lower']+1)[::-1]*v['spacing'] for v in volumes.values()]
    extent = float(max(25., max(np.linalg.norm(s) for s in spans)+8.))
    choices = _triplanar(volumes, output, patient_id, summary, limit, extent, plt)
    static = _static_volume(volumes, output, patient_id, summary, limit, extent, plt)
    interactive = _html_volume(volumes, output, patient_id, summary, limit, extent, go, make_subplots)
    settings = dict(patient_id=str(patient_id), source_grid='model input DHW',
        figure_scope=['paired triplanar CT plus signed IG', 'transparent ROI plus internal IG volume'],
        no_fold_comparison_figure=True, no_occlusion=True, no_habitat_analysis=True,
        slice_selection=choices, colourmap='strong_blue_white_red: #0055ff / #ffffff / #ff1515',
        display_normalization='S=IG/L; display saturates to [-1,1]; signed-power gamma=0.5 colour transfer; raw IG unchanged',
        normalization_formula='S=clip(raw_IG/L,-1,1) for colour display only; spatial interpolation precedes clipping',
        normalization_limit_source=limit_source, normalization_scale_scope=str(scale_scope),
        normalization_denominator_raw_IG_units=raw_limit,
        normalized_display_data='raw IG divided by L without pre-interpolation clipping',
        values_clipped_before_spatial_interpolation=False,
        display_gamma=DISPLAY_GAMMA, colorbar_units='dimensionless normalized signed IG',
        colorbar_label='Normalized signed IG', colorbar_extend='neither',
        colorbar_shape='rectangle with black outline and no extension triangles',
        colorbar_tick_values=colour_ticks().tolist(), colorbar_tick_labels=colour_tick_labels(),
        display_normalized_range=[-1., 1.], normalized_colourbar_limit=1.,
        display_percentile=percentile, percentile_computed_in_this_call=colour_limit is None,
        shared_symmetric_colour_limit=raw_limit,
        fraction_of_in_ROI_absolute_values_above_display_limit=fraction_clipped,
        display_clipping_only=True, raw_signed_IG_unchanged=True, display_crop_extent_mm=extent,
        ct_window_HU=[-125., 225.], overlay_constant_opacity=OVERLAY_ALPHA,
        zero_IG_and_outside_ROI_overlay_transparent=True,
        interpolation_2d='nearest', static_volume=static, interactive_volume=interactive,
        baseline_description=str(summary.get('baseline_description', 'see inference summary')),
        target_description=str(summary.get('target_description', 'UPA minus BPA logit')),
        interpretation='Attribution is relative to the declared baseline and describes classification evidence, not functional lateralisation.',
        geometry= {s: volumes[s]['geometry'] for s in ('left', 'right')},
        files=[p.name for p in targets])
    _write_json(output/'render_settings.json', settings)
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--patient-id', required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--percentile', type=float, default=95.)
    parser.add_argument('--colour-limit', type=float, help='Optional shared positive L in raw IG units')
    parser.add_argument('--scale-scope', default='per_case_bilateral')
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding='utf-8-sig'))
    settings = render_all(args.data_dir, args.output_dir, args.patient_id, summary,
        args.percentile, colour_limit=args.colour_limit, scale_scope=args.scale_scope)
    print('Requested IG figures saved in '+str(args.output_dir.resolve()))
    print('Normalized signed IG colourbar: -1 to 1; raw IG denominator L=%.8g' %
          settings['shared_symmetric_colour_limit'])


if __name__ == '__main__':
    main()
