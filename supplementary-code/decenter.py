"""Decentering of the target iris.

Paper: decentering row of Supplement Table S18; main Sec. 3.4.

Calibration gain: ideal pair of the unshifted SLM case. Target: opaque pupil B
with the iris centre shifted by (dx, dy) lambda/D. Area-weighted (anti-aliased)
iris, sampled-reference readout vector, 128 angles, 3 lambda/D modulation.

Usage (from an empty folder):
    SLM_CODE=<release checkout> SLM_DATA=<folder> LDOM=6|12|15 python decenter.py
SLM_DATA must hold reference-6d-128.npz (readout weights) from the release's
reproduction workflow. The paper quotes 15D with a 12D check.
Output: runs/decenter_L<LDOM>.json (g_pair, g_D and one row per shift with e_pct).
Run time: about 3 min (6D) to 40 min (15D).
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
from common import yj, state
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from aa_iris import area_weights, soften

# Fixed sampled-reference readout vector written by the release workflow.
w = np.load(os.path.join(DATA, 'reference-6d-128.npz'))['weights']
cfg = Configuration(
    diameter_pixels=128,
    spider_pixels=8,
    samples_per_pixel=1,
    domain_diameters=int(__import__('os').environ.get('LDOM', '6')),
    bright_carrier=0.125,
    dark_carrier=-0.125,
    pupil_center_diameters=0.75,
)
D = 128


def gain(j):
    """Gain of a normalized piston tangent j with the fixed readout w."""
    return float(np.sum(w * j))


def shifted_B(dx, dy, radius=8.0):
    """Return a modal model of target B whose centred iris is shifted by (dx, dy) lambda/D."""
    m = ModalModel(cfg, radius)
    g = m.grid
    cache = {}

    def iris(r_lod, carrier=0.0):
        """Area-weighted iris mask; cached per (radius, carrier). Carrier 0 is the shifted target iris."""
        key = (r_lod, carrier)
        if key not in cache:
            if (
                carrier == 0.0
            ):  # target iris: shift centre by (dx,dy) lambda/D using a shifted-coordinate area weight
                fx = g.f[None, :] - dx / D
                fy = g.f[:, None] - dy / D
                rr = r_lod / D
                h = abs(g.f[1] - g.f[0])
                r = np.hypot(fx, fy)
                wgt = (r <= rr).astype(float)
                edge = np.abs(r - rr) < h
                off = (np.arange(32) + 0.5) / 32 - 0.5
                ox, oy = np.meshgrid(off * h, off * h)
                for y, x in zip(*np.nonzero(edge)):
                    wgt[y, x] = np.mean((fx[0, x] + ox) ** 2 + (fy[y, 0] + oy) ** 2 <= rr**2)
                cache[key] = wgt
            else:
                cache[key] = area_weights(g.f, r_lod / D, carrier)
        return cache[key]

    g.iris = iris
    m.envelope_support = (iris(m.iris_radius) > 0) | np.roll(
        iris(m.iris_radius, cfg.bright_carrier) > 0, -m.carrier_index, axis=1
    )
    return m


if __name__ == '__main__':
    t = time.time()
    Q = build_modal_basis(soften(ModalModel(cfg, 8.0)), 'SLM', 3.0, 128, 4)['gram']
    gP = gain(yj(*state(Q, kind='pair'))[1])
    gD = gain(yj(*state(Q, kind='D'))[1])
    out = {'g_pair': gP, 'g_D': gD, 'rows': []}
    for dx, dy in [
        (0, 0),
        (0.02, 0),
        (-0.02, 0),
        (0.05, 0),
        (-0.05, 0),
        (0.1, 0),
        (-0.1, 0),
        (0, 0.02),
        (0, 0.05),
        (0, 0.1),
        (0, -0.1),
    ]:
        B = build_modal_basis(shifted_B(dx, dy), 'B', 3.0, 128, 4)['gram']
        gB = gain(yj(*state(B, kind='D'))[1])
        row = {'dx': dx, 'dy': dy, 'g_B': gB, 'e_pct': 100 * (gB / gP - 1)}
        out['rows'].append(row)
        print(row, flush=True)
    out['wall_s'] = time.time() - t
    json.dump(out, open('runs/decenter_L%s.json' % __import__('os').environ.get('LDOM', '6'), 'w'), indent=1)
