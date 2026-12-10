"""Unmodulated (zero-order) light in the two arrangements.

Paper: Supplement Table S17 (main Sec. 3.3) and the unmodulated-light row of Table S18.

Off-axis (this paper): the leak is a unit unmodulated pupil field that reaches
the off-axis iris (the tail of the zero order). On-axis (earlier work, Refs. 1-2
of the paper): the bright pupil and the leak share the centred iris and the
strip carries its own carrier. Errors are given with strip-pair pooling and with
an added global pi step (2x2 pooling). 6D/128 angles, hard iris, native D vector.

eta: unmodulated power fraction (ETAS); psi: phase of the leak relative to the
modulated field, scanned over 72 values (PSI).

Usage (from an empty folder, with SLM_CODE set):  python unmodulated_light.py
Output: runs/unmodulated_light.json. Run time: about 2 min.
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
import sys, os, json, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from onaxis_model import OnAxis


class LeakOff(ModalModel):
    """Off-axis arrangement whose case C is the bright pupil D plus the unmodulated leak."""
    def relay_modes(self, case, piston=0.0, shadow_phase=0.0):
        if case != 'C':
            return super().relay_modes(case, piston, shadow_phase)
        g = self.grid
        bright, tangent = super().relay_modes('D', piston)
        lm = np.roll(
            self.held_coefficients(g.pupil.astype(complex))
            * g.iris(self.iris_radius, g.config.bright_carrier),
            -self.carrier_index,
            axis=1,
        )
        return bright + lm, tangent


class LeakOn(OnAxis):
    """On-axis arrangement whose case C is the bright pupil plus the unmodulated leak."""
    def relay_modes(self, case, piston=0.0, shadow_phase=0.0):
        if case != 'C':
            return super().relay_modes(case, piston, shadow_phase)
        g = self.grid
        bright, tangent = super().relay_modes('D', piston)
        return (
            bright + self.held_coefficients(g.pupil.astype(complex)) * g.iris(self.iris_radius, 0.0),
            tangent,
        )


def yj(I, J):
    """Flux-normalized image I/F and its piston derivative (same as analysis/common.yj)."""
    F = I.sum()
    return I / F, J / F - I * J.sum() / F**2


ETAS = [1e-5, 1e-4, 1 / 700, 4e-2]
PSI = np.linspace(0, 2 * np.pi, 72, endpoint=False)


def run(name, strip_model, leak_model, QB):
    """Errors for one arrangement: strip model (fields G, K, S) and leak model (leak in slot 2).

    QB is the detector Gram of the opaque target B. Returns and prints a dict with the
    error without leak (eD_pct, pair_pct) and, for each eta, the min/max over psi.
    """
    t = time.time()
    Qs = build_modal_basis(strip_model, 'SLM', 3.0, 128, 4)['gram']
    R = build_modal_basis(leak_model, 'SLM', 3.0, 128, 4)
    Ql = R['gram']
    GG = Qs[..., 0, 0].real
    GK = Qs[..., 0, 1]
    SS = Qs[..., 2, 2].real
    LL = Ql[..., 2, 2].real
    GL = Ql[..., 0, 2]
    KL = Ql[..., 1, 2]
    assert np.allclose(GG, Ql[..., 0, 0].real) and np.allclose(GK, Ql[..., 0, 1])
    jB = yj(QB[..., 0, 0].real, 2 * QB[..., 0, 1].real)[1]
    jD = yj(GG, 2 * GK.real)[1]
    w = jD / np.sum(jD * jD)
    gB = np.sum(w * jB)
    e = lambda I, J: 100 * (gB / np.sum(w * yj(I, J)[1]) - 1)
    J0 = 2 * GK.real
    out = {
        'arrangement': name,
        'eD_pct': e(GG, J0),
        'pair_pct': e(GG + SS, J0),
        'leak_iris_fraction': float(R['flux_gram'][2, 2].real / leak_model.grid.pupil.sum()),
        'leak_det_over_bright_det': float(LL.sum() / GG.sum()),
        'rows': {},
    }
    for eta in ETAS:
        r = {}
        for lab, extra in [('leak_only', 0 * SS), ('strip_pair', SS)]:
            es = []
            es2 = []
            for psi in PSI:
                parts = []
                for p in (psi, psi + np.pi):
                    z = np.sqrt(eta) * np.exp(1j * p)
                    parts.append(
                        (GG + extra + eta * LL + 2 * (z * GL).real, J0 + 2 * (np.conj(z) * np.conj(KL)).real)
                    )
                es.append(e(*parts[0]))
                es2.append(e(parts[0][0] + parts[1][0], parts[0][1] + parts[1][1]))
            r[lab] = {'min': min(es), 'max': max(es), 'with_global_pi': [min(es2), max(es2)]}
        out['rows']['%.3g' % eta] = r
    out['wall_s'] = time.time() - t
    print(json.dumps(out), flush=True)
    return out


if __name__ == '__main__':
    cfg = Configuration(
        diameter_pixels=128,
        spider_pixels=8,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=0.125,
        dark_carrier=-0.125,
        pupil_center_diameters=0.75,
    )
    QB = build_modal_basis(ModalModel(cfg, 8.0), 'B', 3.0, 128, 4)['gram']
    res = [
        run('off-axis (paper)', ModalModel(cfg, 8.0), LeakOff(cfg, 8.0), QB),
        run('on-axis', OnAxis(cfg, 8.0), LeakOn(cfg, 8.0), QB),
    ]
    os.makedirs('runs', exist_ok=True)
    json.dump(res, open('runs/unmodulated_light.json', 'w'), indent=1)
