"""Zero order of the strip ramp.

Paper: Supplement S16, Table S27; main Sec. 3.3.

Field = G + K + e^{i phi} S + z e^{i theta} S0, where S is the tilted strip field
(across: strip carrier -q; along: ramp along the strip) and S0 the untilted strip
(strip carrier 0), both from the public modal operators at 6D/128. The bright
blocks of the two runs are identical (checked by an assertion). A strip-phase
step made as a pattern shift leaves S0 unchanged, so the pooled pair keeps the
G-S0 interference. Reports the pooled-pair error over theta (360 values) for
zero-order power fractions z^2 = 1e-4, 1e-3, 1e-2 relative to the strip power.

Usage (from an empty folder, with SLM_CODE set):  python zero_order.py
Output: runs/s16/zero_order.json (also printed). Run time: about 2 min.
"""

import os, sys, json

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
for _p in (CODE, os.path.join(CODE, 'analysis')):
    sys.path.insert(0, _p)
import numpy as np
from common import yj, state, phases
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from orthogonal_carrier import OrthogonalStripModel


def grams(kind, dark):
    """Return (configuration, SLM Gram, target-B Gram) for kind 'across' or 'along'."""
    cfg = Configuration(
        diameter_pixels=128,
        spider_pixels=8,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=0.125,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )
    M = OrthogonalStripModel if kind == 'along' else ModalModel
    return (
        cfg,
        build_modal_basis(M(cfg, 8.0), 'SLM', 3.0, 128, 4)['gram'],
        build_modal_basis(ModalModel(cfg, 8.0), 'B', 3.0, 128, 4)['gram'],
    )


def pair_state(Q, Q0, theta, z):
    """Pooled pair (strip cross terms removed) plus the zero-order field z e^{i theta} S0."""
    gg, gk, ss = Q[..., 0, 0].real, Q[..., 0, 1], Q[..., 2, 2].real
    f = z * np.exp(1j * theta)
    I = gg + ss + abs(f) ** 2 * Q0[..., 2, 2].real + 2 * (f * Q0[..., 0, 2]).real
    J = 2 * (gk + np.conj(f) * np.conj(Q0[..., 1, 2])).real
    return I, J


res = {}
cfg0, Q0, B = grams('across', 0.0)
jB = yj(*state(B, kind='D'))[1]
for kind in ('across', 'along'):
    cfg, Q, _ = grams(kind, -0.125)
    assert np.allclose(Q[..., :2, :2], Q0[..., :2, :2]), 'bright blocks differ'
    jD = yj(*state(Q, kind='D'))[1]
    w = jD / np.sum(jD * jD)
    gB = np.sum(w * jB)
    out = {}
    for z2 in (1e-4, 1e-3, 1e-2):
        z = np.sqrt(z2)
        pe = [100 * (gB / np.sum(w * yj(*pair_state(Q, Q0, t, z))[1]) - 1) for t in phases(360)]
        out[f'z2={z2:g}'] = {'pair_with_zero_order': [float(min(pe)), float(max(pe))]}
    out['pair_no_zero_order'] = float(100 * (gB / np.sum(w * yj(*state(Q, kind='pair'))[1]) - 1))
    res[kind] = out
    print(kind, out, flush=True)
json.dump(res, open((os.makedirs('runs/s16', exist_ok=True) or 'runs/s16/zero_order.json'), 'w'), indent=1)
