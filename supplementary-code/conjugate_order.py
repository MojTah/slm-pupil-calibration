"""Conjugate strip order.

Paper: main Sec. 3.3; Supplement S11.6 and Table S21; conjugate-order rows of Fig. 7 / Table S18.

Two commands: the worked strip tilt (-q, 0) and the tilt along the strip (0, +q),
6D/128, hard iris, native D vector. A four-field detector Gram (bright G, piston
derivative K, leaked strip field S, conjugate copy) is built with the public
operators. The conjugate copy is the strip field with tilt (+q, 0) or (0, -q) and
enters with coefficient c exp(i(theta - phi)); its power c^2 is scanned (0, 1e-3,
3e-3, 1e-2) with theta over 72 values and phi over 360 values.

Usage (from an empty folder, with SLM_CODE set):  python conjugate_order.py
Output: runs/conjugate_order.json: for each command and each c^2 the [min, max]
error (%) of a single exposure, an opposite-phase pair and a four-step set.
Run time: about 3 min per command.
"""

import os, sys, json

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
sys.path.insert(0, CODE)
os.makedirs('runs', exist_ok=True)  # results go under ./runs
import numpy as np
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis, crop_detector


def cfg(dark):
    """Worked geometry (6D/128, strip 8 px, q = 0.125) with strip carrier dark."""
    return Configuration(
        diameter_pixels=128,
        spider_pixels=8,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=0.125,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )


class AlongStrip(ModalModel):
    """Strip tilt along y with frequency sy (bright tilt +q along x unchanged)."""

    sy = 0.125

    def relay_modes(self, case, piston=0.0, shadow_phase=0.0):
        if case != 'C':
            return super().relay_modes(case, piston, shadow_phase)
        g = self.grid
        phase = (
            piston * g.piston_shape
            + 2
            * np.pi
            * np.where(g.shadow, self.sy * g.pixel_x[:, None], g.config.bright_carrier * g.pixel_x[None, :])
            + shadow_phase * g.shadow
        )
        command = g.pupil * np.exp(1j * phase)
        mask = g.iris(self.iris_radius, g.config.bright_carrier)
        return tuple(
            np.roll(self.held_coefficients(v) * mask, -self.carrier_index, axis=1)
            for v in (command, 1j * g.piston_shape * command)
        )


def gram(model, modes, modulation=3.0, angles=128, det=4):
    """Detector Gram <Z_i^* Z_j> of the given relay fields, averaged over modulation angles.

    Same construction as the release's build_modal_basis, for any number of fields.
    """
    g = model.grid
    side = g.config.diameter_pixels * det
    n = len(modes)
    raw = np.zeros((g.n, g.n, n, n), dtype=complex)
    for tilt in model.tilts(modulation, angles):
        f = [model.envelope(m, tilt) for m in modes]
        for i in range(n):
            for j in range(i, n):
                raw[..., i, j] += f[i].conj() * f[j] / angles
    out = np.zeros((side, side, n, n), dtype=complex)
    for i in range(n):
        for j in range(i, n):
            p = (
                model.integrate_real_product(raw[..., i, j].real)
                if i == j
                else model.integrate_product(raw[..., i, j])
            )
            v = crop_detector(p, side)
            out[..., i, j] = v
            out[..., j, i] = v.conj()
    return out


def build(command):
    """Return (model, four-field Gram) for command 'worked' or 'along'."""
    base = ModalModel(cfg(-0.125), 8.0)
    bright, tangent = base.relay_modes('D')
    if command == 'worked':
        leak = base.relay_modes('C')[0] - bright
        gm = ModalModel(cfg(+0.125), 8.0)
        ghost = gm.relay_modes('C')[0] - gm.relay_modes('D')[0]
    else:
        lm = AlongStrip(cfg(-0.125), 8.0)
        lm.sy = +0.125
        leak = lm.relay_modes('C')[0] - bright
        gm = AlongStrip(cfg(-0.125), 8.0)
        gm.sy = -0.125
        ghost = gm.relay_modes('C')[0] - bright
    return base, gram(base, [bright, tangent, leak, ghost])


def I_J(Q, u, du):
    """Image and piston tangent for field coefficients u and their piston derivative du."""
    I = np.einsum('...i,...ij,...j->...', u.conj(), Q, u).real
    J = 2 * np.einsum('...i,...ij,...j->...', u.conj(), Q, du).real
    return I, J


def jvec(I, J):
    """Piston tangent of the flux-normalized image."""
    F = I.sum()
    return J / F - I * J.sum() / F**2


def reduce(Q, w):
    """Pre-contract the Gram with the readout w: totals needed by gain_red()."""
    SF = Q.sum((0, 1))
    SIw = np.einsum('xy,xyab->ab', w, Q)
    TJ = Q[..., :, 1].sum((0, 1))
    TJw = np.einsum('xy,xya->a', w, Q[..., :, 1])
    return SF, SIw, TJ, TJw


def gain_red(R, us):
    """Gain of the pooled exposures with coefficient vectors us, from the reduced Gram R."""
    SF, SIw, TJ, TJw = R
    F = Iw = J = Jw = 0.0
    for u in us:
        F += (u.conj() @ SF @ u).real
        Iw += (u.conj() @ SIw @ u).real
        J += 2 * (u.conj() @ TJ).real
        Jw += 2 * (u.conj() @ TJw).real
    return Jw / F - Iw * J / F**2


if __name__ == '__main__':
    out = {}
    QB = build_modal_basis(ModalModel(cfg(-0.125), 8.0), 'B', 3.0, 128, 4)['gram'][..., :2, :2]
    for command in ('worked', 'along'):
        base, Q = build(command)
        uD = np.array([1, 0, 0, 0], complex)
        du = np.array([0, 1, 0, 0], complex)
        jD = jvec(*I_J(Q, uD, du))
        w = jD / (jD**2).sum()
        uB = np.array([1, 0], complex)
        jB = jvec(*I_J(QB, uB, du[:2]))
        gB = (w * jB).sum()
        R = reduce(Q, w)
        U = lambda p, c, th: np.array([1, 0, np.exp(1j * p), c * np.exp(1j * (th - p))])
        res = {'gB_over_gD': float(gB / gain_red(R, [uD]))}
        phis = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        ths = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        for c2 in (0.0, 1e-3, 3e-3, 1e-2):
            c = np.sqrt(c2)
            single = []
            pair = []
            quad = []
            for th in (ths if c2 else [0.0]):
                for p in phis:
                    single.append(gB / gain_red(R, [U(p, c, th)]) - 1)
                    pair.append(gB / gain_red(R, [U(p, c, th), U(p + np.pi, c, th)]) - 1)
                    quad.append(gB / gain_red(R, [U(p + k * np.pi / 2, c, th) for k in range(4)]) - 1)
            res[str(c2)] = {
                k: [100 * min(v), 100 * max(v)]
                for k, v in (('single', single), ('pair', pair), ('four_step', quad))
            }
            print(command, c2, res[str(c2)], flush=True)
        # leakage and ghost relative powers on detector
        res['strip_over_bright_power'] = float((Q[..., 2, 2].real.sum() / Q[..., 0, 0].real.sum()))
        res['ghost_unit_over_bright_power'] = float((Q[..., 3, 3].real.sum() / Q[..., 0, 0].real.sum()))
        out[command] = res
    json.dump(out, open('runs/conjugate_order.json', 'w'), indent=1)
