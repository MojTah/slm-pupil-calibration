"""One-sided poke, imperfect pair and modulation radius (extension of command_family.run).

Paper: Supplement S16, Tables S24-S25; main Sec. 3.3 ("Poke convention") and Sec. 4.

Symmetric poke: the two halves of the pupil at -a/2 and +a/2. A one-sided poke
(0 on one half, a on the other) equals a symmetric poke at strip phase
phi - s a/2; s = +1 and s = -1 are the two conventions, both reported. This adds
the tangent term s kappa Im(e^{i phi} Q02). kappa is the residual coherence of an
imperfect pair (1 = single exposure, 0.1 reported as well). 6D/128, hard iris,
native D vector, 360 strip phases.

Usage (from an empty folder, with SLM_CODE set):
    python one_sided.py across|along STRIP_PX STRIP_CARRIER [MODULATION]
MODULATION is the modulation radius in lambda/D (default 3).
Output: runs/s16/one_sided_<kind>_s<STRIP_PX>_q<CARRIER>_m<MOD>.json (skipped if it
exists). Keys k<kappa>_s<s>: fixed-readout and state-built [min, max] errors (%).
Run time: about 50 s per case.
"""

import os, sys, json, time

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
for _p in (CODE, os.path.join(CODE, 'analysis')):
    sys.path.insert(0, _p)
import numpy as np
from common import yj, state, phases
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from orthogonal_carrier import OrthogonalStripModel


def st(Q, phi, kappa=1.0, s=0):
    """Image and piston tangent of one exposure at strip phase phi, coherence kappa, poke side s."""
    gg, gk, ss = Q[..., 0, 0].real, Q[..., 0, 1], Q[..., 2, 2].real
    e = np.exp(1j * phi)
    I = gg + ss + 2 * kappa * (e * Q[..., 0, 2]).real
    J = 2 * (gk + kappa * np.conj(e) * np.conj(Q[..., 1, 2])).real + s * kappa * (e * Q[..., 0, 2]).imag
    return I, J


def run(
    dark,
    model=ModalModel,
    D=128,
    strip=8,
    q=0.125,
    radius=8.0,
    angles=128,
    nph=360,
    mod=3.0,
    kappas=(1.0, 0.1),
):
    """Return the errors of one strip command for kappa in kappas and s in (0, +1, -1)."""
    cfg = Configuration(
        diameter_pixels=D,
        spider_pixels=strip,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=q,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )
    B = build_modal_basis(ModalModel(cfg, radius), 'B', mod, angles, 4)['gram']
    jB = yj(*state(B, kind='D'))[1]
    Q = build_modal_basis(model(cfg, radius), 'SLM', mod, angles, 4)['gram']
    jD = yj(*state(Q, kind='D'))[1]
    w = jD / np.sum(jD * jD)
    gB = np.sum(w * jB)
    jP = yj(*state(Q, kind='pair'))[1]
    out = {
        'dark_carrier': dark,
        'model': model.__name__,
        'strip': strip,
        'mod': mod,
        'D': D,
        'pS_pct': float(100 * Q[..., 2, 2].real.sum() / (Q[..., 0, 0].real + Q[..., 2, 2].real).sum()),
        'pair': float(100 * (gB / np.sum(w * jP) - 1)),
        'pairbuilt': float(100 * (np.sum(jP * jB) / np.sum(jP * jP) - 1)),
    }
    # zero-piston readout offset span (fixed readout), r = sum w y
    yB = yj(*state(B, kind='D'))[0]
    rB = np.sum(w * yB)
    for kappa in kappas:
        for s in (0, +1, -1):
            g = []
            sb = []
            r = []
            for p in phases(nph):
                y, j = yj(*st(Q, p, kappa, s))
                g.append(np.sum(w * j))
                r.append(np.sum(w * y))
                sb.append(100 * (np.sum(j * jB) / np.sum(j * j) - 1))
            e = 100 * (gB / np.array(g) - 1)
            key = f'k{kappa:g}_s{s:+d}'
            out[key] = {
                'fixed': [float(e.min()), float(e.max())],
                'statebuilt': [float(min(sb)), float(max(sb))],
            }
            if s == 0:
                out[key]['offset_span_rad'] = float(max(r) - min(r))
    return out


if __name__ == '__main__':
    kind, strip, dark = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    mod = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
    fn = f'runs/s16/one_sided_{kind}_s{strip}_q{dark:+.5f}_m{mod:g}.json'
    if os.path.exists(fn):
        sys.exit()
    t = time.time()
    r = run(dark, OrthogonalStripModel if kind == 'along' else ModalModel, strip=strip, mod=mod)
    r.update(kind=kind, wall_s=time.time() - t)
    os.makedirs('runs/s16', exist_ok=True)
    json.dump(r, open(fn, 'w'), indent=1)
    print(json.dumps(r))
