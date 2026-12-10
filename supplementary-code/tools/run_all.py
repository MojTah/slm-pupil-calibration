"""Run every calculation of the Supplementary Code and collect the outputs.

Each case runs in its own empty folder OUT/<case>/ with one numerical thread, and
its log is kept in OUT/<case>/log.txt. The list of cases is built from the files
in expected/, so it is exactly the set of runs used for the paper.

Usage:
    SLM_CODE=<release checkout> SLM_DATA=<array folder> \\
        python tools/run_all.py OUT [--jobs N] [--only SUBSTRING] [--code-dir DIR]

--only runs the cases whose name contains SUBSTRING (repeatable).
--code-dir runs the scripts of another copy of this code (default: this folder).
Cases that need SLM_DATA (decenter_*, reconstructor_geometry, phase_sensitivity,
contraction_6) are skipped with a message when SLM_DATA is not set.
Then compare with:  python tools/compare_outputs.py OUT expected
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def cases(expected):
    """Return {name: (script, args, extra_env, output_file)}; output_file is relative to the case folder."""
    c = {}
    for carrier in ('0', '-0.0625', '-0.125', '-0.25', '-0.5', 'orth'):
        c[f'cmd_{carrier}'] = ('command_family.py', [carrier], {}, f'runs/cmd_{carrier}.json')
    c['onaxis'] = ('onaxis.py', [], {}, 'runs/onaxis.json')
    c['onaxis_L12_worked'] = ('onaxis.py', [], {'LDOM': '12', 'CASES': "[(-0.125,'x')]"}, 'runs/onaxis.json')
    c['unmodulated_light'] = ('unmodulated_light.py', [], {}, 'runs/unmodulated_light.json')
    for L in ('6', '12', '15'):
        c[f'decenter_L{L}'] = ('decenter.py', [], {'LDOM': L}, f'runs/decenter_L{L}.json')
    c['conjugate_order'] = ('conjugate_order.py', [], {}, 'runs/conjugate_order.json')
    c['reconstructor_geometry'] = ('reconstructor_geometry.py', [], {}, 'runs/reconstructor_geometry.json')
    c['phase_sensitivity'] = ('phase_sensitivity.py', [], {}, 'log.txt')
    c['pupil_contrast'] = ('pupil_contrast.py', [], {}, 'runs/s16/pupil_contrast.json')
    c['zero_order'] = ('zero_order.py', [], {}, 'runs/s16/zero_order.json')
    for f in sorted((expected / 'scan').glob('*.json')):
        kind, s, q = re.fullmatch(r'(across|along)_s(\d+)_q([-+][\d.]+)\.json', f.name).groups()
        q = repr(json.loads(f.read_text())['dark_carrier'])  # the name rounds the carrier; use the exact value
        c['scan_' + f.stem] = ('strip_geometry_scan.py', [kind, s, q], {}, f'runs/scan/{f.name}')
    for f in sorted((expected / 's16').glob('one_sided_*.json')):
        kind, s, q, m = re.fullmatch(r'one_sided_(across|along)_s(\d+)_q([-+][\d.]+)_m([\d.]+)\.json', f.name).groups()
        q = repr(json.loads(f.read_text())['dark_carrier'])
        c[f.stem] = ('one_sided.py', [kind, s, q, m], {}, f'runs/s16/{f.name}')
    for f in sorted((expected / 's16').glob('pixel_coupling_*.json')):
        kind, sig, st = re.fullmatch(r'pixel_coupling_(across|along)_sig([\d.]+)_st([\d.]+)\.json', f.name).groups()
        c[f.stem] = ('pixel_coupling.py', [kind, sig, st], {}, f'runs/s16/{f.name}')
    c['fig_detector'] = ('figures/fig_detector.py', ['out'], {}, 'out/fig_detector.json')
    c['fig_optics'] = ('figures/fig_optics.py', ['out'], {}, 'out/layout.png')
    c['fig_geometry'] = ('figures/fig_geometry.py', [str(expected / 'scan'), 'out'], {}, 'out/strip-geometry.png')
    return c


NEEDS_DATA = ('decenter_', 'reconstructor_geometry', 'phase_sensitivity')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--only', action='append')
    ap.add_argument('--code-dir', type=Path, default=HERE)
    a = ap.parse_args()
    code = a.code_dir.resolve()
    table = cases(HERE / 'expected')
    if a.only:
        table = {k: v for k, v in table.items() if any(s in k for s in a.only)}
    if 'SLM_CODE' not in os.environ:
        sys.exit('Set SLM_CODE to a checkout of slm-pupil-calibration v0.4.0 (commit 0c335a1).')
    if not os.environ.get('SLM_DATA'):
        skipped = [k for k in table if k.startswith(NEEDS_DATA)]
        table = {k: v for k, v in table.items() if k not in skipped}
        if skipped:
            print('SLM_DATA not set; skipped:', ', '.join(skipped))
    a.out.mkdir(parents=True, exist_ok=True)

    def run(item):
        name, (script, args, extra, _) = item
        folder = (a.out / name).resolve()
        folder.mkdir(exist_ok=False)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   MPLBACKEND='Agg', SOURCE_DATE_EPOCH='0', **extra)
        t = time.time()
        with open(folder / 'log.txt', 'w') as log:
            rc = subprocess.call([sys.executable, str(code / script), *args], cwd=folder, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        print(f'{name}: exit {rc}, {time.time() - t:.0f} s', flush=True)
        return rc

    with ThreadPoolExecutor(a.jobs) as pool:
        codes = list(pool.map(run, sorted(table.items(), key=lambda kv: kv[0].startswith('decenter_L15'), reverse=True)))
    failed = sum(1 for r in codes if r)
    print(f'{len(codes) - failed} of {len(codes)} cases finished without error')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
