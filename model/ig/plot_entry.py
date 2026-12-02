#!/usr/bin/env python3
"""Offline renderer entry in habitat; optional dependencies stay in this code folder."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
VENDOR = HERE/'.plot_dependencies'
ACTIVE_VENDOR = None
PINS = ['matplotlib==3.9.4', 'plotly==5.24.1', 'contourpy==1.3.0', 'cycler==0.12.1',
        'fonttools==4.55.8', 'kiwisolver==1.4.7', 'pillow==10.4.0', 'pyparsing==3.1.4',
        'python-dateutil==2.9.0.post0', 'six==1.17.0', 'packaging==24.2', 'tenacity==8.5.0']


def modules_ok():
    global ACTIVE_VENDOR
    for folder in (VENDOR,):
        if folder.is_dir():
            sys.path.insert(0, str(folder))
            ACTIVE_VENDOR = folder
            break
    for name in ('numpy', 'scipy', 'matplotlib', 'matplotlib.pyplot', 'plotly.graph_objects'):
        try:
            importlib.import_module(name)
        except (ImportError, RuntimeError, ValueError, AttributeError, OSError) as exc:
            return False, '%s: %s' % (name, exc)
    import matplotlib
    import plotly
    if tuple(int(v) for v in matplotlib.__version__.split('.')[:2]) < (3, 6):
        return False, 'matplotlib must be >=3.6 for the renderer/alignment tools'
    if tuple(int(v) for v in plotly.__version__.split('.')[:2]) < (5, 24):
        return False, 'plotly must be >=5.24 for the bundled volume renderer'
    return True, ''


def ensure_dependencies():
    import os
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.matplotlib_cache'))
    ok, reason = modules_ok()
    if not ok:
        raise RuntimeError('Plotting dependencies unavailable: %s. Run: python plot_entry.py --prepare in habitat.' % reason)
    return dict(python=sys.version,
        versions={name:importlib.import_module(name).__version__ for name in ('numpy','scipy','matplotlib','plotly')},
        dependency_directory=str(ACTIVE_VENDOR) if ACTIVE_VENDOR else 'active environment',
        environment_modified=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--patient-id')
    p.add_argument('--percentile', type=float, default=95.)
    p.add_argument('--colour-limit', type=float, help='Optional shared positive raw IG denominator')
    p.add_argument('--scale-scope', default='per_case_bilateral')
    args = p.parse_args()
    import os
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['MPLCONFIGDIR'] = str(HERE/'.matplotlib_cache')
    ok, reason = modules_ok()
    if args.prepare and not ok:
        # Never change NumPy/SciPy or install into the original model environment.
        import numpy
        import scipy
        print('Preparing isolated plotting dependencies; NumPy/SciPy and model environments remain unchanged.', flush=True)
        command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps',
                   '--upgrade', '--target', str(VENDOR)]
        wheels = HERE/'offline_plot_wheels'
        if wheels.is_dir() and list(wheels.glob('*.whl')):
            print('Using packaged offline Linux/Python3.9 plotting wheels.', flush=True)
            command += ['--no-index', '--find-links', str(wheels)]
        command += PINS
        subprocess.check_call(command)
        # Fresh process avoids partially imported matplotlib modules after a missing dependency.
        subprocess.check_call([sys.executable, '-u', str(Path(__file__).resolve()), '--check-only'])
        return
    if not ok:
        raise RuntimeError('Plotting dependencies unavailable: %s. Run: python plot_entry.py --prepare in habitat.' % reason)
    if args.check_only or args.prepare:
        print('Plot dependencies OK; no patient IG/rendering performed.', flush=True)
        return
    if args.data_dir is None or args.output_dir is None or args.patient_id is None:
        p.error('--data-dir, --output-dir and --patient-id are required for rendering')
    from render_ig import render_all
    summary = json.loads((args.data_dir/'summary.json').read_text(encoding='utf-8-sig'))
    render_all(args.data_dir, args.output_dir, args.patient_id, summary, percentile=args.percentile,
               colour_limit=args.colour_limit, scale_scope=args.scale_scope)
    versions = {name:getattr(importlib.import_module(name), '__version__', 'unknown')
                for name in ('numpy', 'scipy', 'matplotlib', 'plotly')}
    (args.output_dir/'plot_runtime.json').write_text(json.dumps(dict(python=sys.version,
        versions=versions, dependency_directory=str(ACTIVE_VENDOR) if ACTIVE_VENDOR else 'active environment'), indent=2), encoding='utf-8')
    required = list(args.output_dir.glob('*.png')) + list(args.output_dir.glob('*.pdf')) + list(args.output_dir.glob('*.html'))
    if not any(p.suffix == '.html' for p in required) or not any(p.suffix == '.png' for p in required):
        raise RuntimeError('Requested slice/volume outputs missing')
    (args.output_dir/'RENDER_COMPLETE.json').write_text(json.dumps(dict(status='complete',
        patient_id=args.patient_id, files=[p.name for p in required]), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
