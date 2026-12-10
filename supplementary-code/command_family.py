"""Strip-command family: transfer error against the strip (dark) carrier.

Paper: Supplement Table S19; main Fig. 5 (bright-pupil tilt).

Fixed geometry: 6D modal domain, pupil D = 128 px, strip 8 px, bright carrier
q = 0.125 /px, hard iris of radius 8 lambda/D, modulation 3 lambda/D with 128
angles, readout vector built from the bright-only pupil D ("native D vector"),
360 strip phases. Only the carrier of the strip changes.

Usage (from an empty folder, with SLM_CODE set):
    python command_family.py CARRIER   # strip carrier in 1/px: 0, -0.0625, -0.125, -0.25, -0.5
    python command_family.py orth      # strip tilted along the strip (OrthogonalStripModel)

Output: runs/cmd_<CARRIER>.json (runs/cmd_orth.json), also printed. All errors in percent:
    pS_pct      leaked strip power / (bright + strip) power on the detector
    BD_pct      gain of the opaque target B relative to the bright-only pupil D
    coh         [min, max] over strip phase of the single-exposure (coherent) error
    pair        error after pooling the two opposite-phase exposures
    statebuilt  [min, max] error of a reconstructor built from one exposure
    pairbuilt   error of a reconstructor built from the pooled pair
    wall_s      run time in seconds (varies between runs)
Errors are e = 100 (g_B / g - 1): the scale error made when the gain g measured
with the SLM pattern is used for the target B.

run() is also imported by strip_geometry_scan.py. Run time: about 40 s per command.
"""

import os, sys

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
# SLM_DATA: folder with the arrays written by that release's reproduction workflow
#           (reference-6d-128.npz and the detector-Gram .npz files); only some scripts read it.
CODE = os.environ['SLM_CODE']
DATA = os.environ.get('SLM_DATA', '')
# Make the release modules (simulation, modal_simulation, analysis/common, ...) importable.
for _p in (CODE, os.path.join(CODE, 'analysis'), os.path.join(CODE, 'analysis', 'iris-sampling')):
    sys.path.insert(0, _p)
os.makedirs('runs', exist_ok=True)  # results go under ./runs
import sys, json, time
import numpy as np
from common import yj, state, phases
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from orthogonal_carrier import OrthogonalStripModel


def run(dark, model=ModalModel, D=128, strip=8, q=0.125, radius=8.0, angles=128, nph=360, mod=3.0):
    """Return the transfer errors of one strip command (see the module docstring for the keys).

    dark: strip carrier in 1/px; model: ModalModel (strip tilt across the strip) or
    OrthogonalStripModel (tilt along the strip). Other arguments fix the geometry.
    """
    cfg = Configuration(
        diameter_pixels=D,
        spider_pixels=strip,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=q,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )
    # Detector Grams of the opaque target B and of the SLM command (fields G, K, S).
    B = build_modal_basis(ModalModel(cfg, radius), 'B', mod, angles, 4)['gram']
    jB = yj(*state(B, kind='D'))[1]
    Q = build_modal_basis(model(cfg, radius), 'SLM', mod, angles, 4)['gram']
    jD = yj(*state(Q, kind='D'))[1]
    jP = yj(*state(Q, kind='pair'))[1]
    w = jD / np.sum(jD * jD)  # fixed readout vector, normalized so that D has unit gain
    gB = np.sum(w * jB)
    gains = []
    sb = []
    # Single exposures over the strip phase p.
    for p in phases(nph):
        j = yj(*state(Q, p))[1]
        gains.append(np.sum(w * j))
        sb.append(100 * (np.sum(j * jB) / np.sum(j * j) - 1))
    e = 100 * (gB / np.array(gains) - 1)
    gg = Q[..., 0, 0].real
    ss = Q[..., 2, 2].real
    return {
        'dark_carrier': dark,
        'model': model.__name__,
        'pS_pct': 100 * ss.sum() / (gg + ss).sum(),
        'BD_pct': 100 * (gB / np.sum(w * jD) - 1),
        'coh': [float(e.min()), float(e.max())],
        'pair': float(100 * (gB / np.sum(w * jP) - 1)),
        'statebuilt': [float(min(sb)), float(max(sb))],
        'pairbuilt': float(100 * (np.sum(jP * jB) / np.sum(jP * jP) - 1)),
    }


if __name__ == '__main__':
    which = sys.argv[1]
    t = time.time()
    if which == 'orth':
        r = run(-0.125, OrthogonalStripModel)
    else:
        r = run(float(which))
    r['wall_s'] = time.time() - t
    json.dump(r, open(f'runs/cmd_{which}.json', 'w'), indent=1)
    print(json.dumps(r))
