"""Shared physical-grid, figure alignment and plotting helpers; no model/attribution code."""
import json
from pathlib import Path
import numpy as np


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


def _rotation(yaw_degrees, pitch_degrees):
    yaw, pitch = np.deg2rad([yaw_degrees, pitch_degrees])
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.]])
    rx = np.array([[1., 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    return rx @ rz
