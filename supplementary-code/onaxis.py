"""On-axis encoding: transfer error of the arrangement of earlier work.

Paper: Supplement Table S20; main Sec. 3.3 and Fig. 5.

The bright pupil has no carrier and passes a centred iris; only the strip is
deflected by its own carrier (public modal operators, 128 angles, 3 lambda/D
modulation, 8 lambda/D hard iris, native D vector, 360 strip phases).

Usage (from an empty folder, with SLM_CODE set):
    python onaxis.py
Environment (optional):
    LDOM   modal domain in pupil diameters (default 6)
    CASES  Python list of (strip carrier, direction) pairs; default
           "[(-0.125,'x'),(-0.25,'x'),(-0.5,'x'),(0.125,'y'),(-0.0625,'x')]".
           expected/onaxis_L12_worked.json is the run LDOM=12 CASES="[(-0.125,'x')]".
Output: runs/onaxis.json, one entry per case (BD_pct, pS_pct, coh, pair: as in
command_family.py). Run time: about 40 s per case at 6D.

The OnAxis class is repeated in onaxis_model.py, which other scripts import.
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
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis


class OnAxis(ModalModel):
    """Modal model of the on-axis arrangement.

    strip_dir: 'x' tilts the strip across the strip, 'y' along it; the strip
    carrier is Configuration.dark_carrier.
    """
    strip_dir = 'x'

    def relay_modes(self, case, piston=0.0, shadow_phase=0.0):
        """Return (field, piston derivative) after the iris for case 'B', 'D' or 'C'."""
        g = self.grid
        if case in ('B', 'D'):
            return super().relay_modes('B', piston)
        q = g.config.dark_carrier
        coord = (
            g.pixel_x[:, None] * np.ones_like(g.pixel_x)[None, :]
            if self.strip_dir == 'y'
            else g.pixel_x[None, :] * np.ones_like(g.pixel_x)[:, None]
        )
        phase = piston * g.piston_shape + g.shadow * (2 * np.pi * q * coord + shadow_phase)
        command = g.pupil * np.exp(1j * phase)
        mask = g.iris(self.iris_radius, 0.0)
        return tuple(self.held_coefficients(v) * mask for v in (command, 1j * g.piston_shape * command))


def yj(I, J):
    """Flux-normalized image I/F and its piston derivative (same as analysis/common.yj)."""
    F = I.sum()
    return I / F, J / F - I * J.sum() / F**2


def st(Q, phi=None, kind='C'):
    """Image and piston tangent: kind 'D' strip removed, 'pair' pooled pair, else one exposure at phase phi."""
    GG = Q[..., 0, 0].real
    GK = Q[..., 0, 1]
    if kind == 'D':
        return GG, 2 * GK.real
    SS = Q[..., 2, 2].real
    if kind == 'pair':
        return GG + SS, 2 * GK.real
    e = np.exp(1j * phi)
    return GG + SS + 2 * (e * Q[..., 0, 2]).real, 2 * (GK + np.conj(e) * np.conj(Q[..., 1, 2])).real


out = []
import os

CASES = eval(os.environ.get('CASES', "[(-0.125,'x'),(-0.25,'x'),(-0.5,'x'),(0.125,'y'),(-0.0625,'x')]"))
for dark, dirn in CASES:
    t = time.time()
    cfg = Configuration(
        diameter_pixels=128,
        spider_pixels=8,
        samples_per_pixel=1,
        domain_diameters=int(os.environ.get('LDOM', '6')),
        bright_carrier=0.125,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )
    M = OnAxis(cfg, 8.0)
    M.strip_dir = dirn
    Q = build_modal_basis(M, 'SLM', 3.0, 128, 4)['gram']
    QB = build_modal_basis(ModalModel(cfg, 8.0), 'B', 3.0, 128, 4)['gram']
    jB = yj(*st(QB, kind='D'))[1]
    jD = yj(*st(Q, kind='D'))[1]
    w = jD / np.sum(jD * jD)
    gB = np.sum(w * jB)
    e = [
        100 * (gB / np.sum(w * yj(*st(Q, p))[1]) - 1) for p in np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ]
    pS = 100 * Q[..., 2, 2].real.sum() / (Q[..., 0, 0].real + Q[..., 2, 2].real).sum()
    r = {
        'strip_carrier': dark,
        'dir': dirn,
        'BD_pct': 100 * (gB / np.sum(w * jD) - 1),
        'pS_pct': pS,
        'coh': [min(e), max(e)],
        'pair': 100 * (gB / np.sum(w * yj(*st(Q, kind='pair'))[1]) - 1),
        'wall_s': time.time() - t,
    }
    print(json.dumps(r), flush=True)
    out.append(r)
json.dump(out, open('runs/onaxis.json', 'w'), indent=1)
