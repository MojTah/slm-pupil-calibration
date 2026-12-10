"""Sensitivity of opposite-phase pooling to pixel coupling on the SLM.

Paper: Supplement S16, Table S28; main Sec. 4.

Pixel crosstalk: the wrapped commanded phase (ramp + strip phase, in [0, 2 pi))
is convolved with a Gaussian of SIGMA px (fringing-field low-pass) and may be
scaled by (1 + STROKE). The strip-phase step is applied before wrapping, so a pi
step of the 8 px ramp is a 4 px pattern shift, as on a bench. The piston poke is
kept ideal (added after the low-pass, not smoothed), so the test isolates the
mask pattern; motion of the wrap points with piston is neglected.
Readout: native D vector of the ideal (unsmoothed) model, 6D/128, 3 lambda/D
modulation, hard 8 lambda/D iris. A control with the same smoothed phase map but
no strip light gives its own readout and reference gain.

Usage (from an empty folder, with SLM_CODE set):
    python pixel_coupling.py across|along SIGMA STROKE
Output: runs/s16/pixel_coupling_<kind>_sig<SIGMA>_st<STROKE>.json (skipped if it
exists): single-exposure and pooled-pair errors (%) against target B and against
the control, over 8 phase pairs. Run time: about 6 min per case.
"""

import os, sys, json, time

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
for _p in (CODE, os.path.join(CODE, 'analysis')):
    sys.path.insert(0, _p)
import numpy as np
from scipy.ndimage import gaussian_filter
from common import yj, state
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis
from orthogonal_carrier import OrthogonalStripModel


class Coupled(ModalModel):
    """Modal model whose commanded phase is low-pass filtered (pixel coupling).

    sigma: Gaussian width in px; stroke: relative phase-stroke error; along: strip
    tilt along the strip; smooth_piston: also smooth the piston poke (off here).
    """
    sigma = 0.0
    stroke = 0.0
    along = False
    smooth_piston = False

    def smooth(self, x):
        """Gaussian low-pass with periodic edges (identity when sigma is 0)."""
        return gaussian_filter(x, self.sigma, mode='wrap') if self.sigma > 0 else x

    def c_modes(self, shadow_phase, dark_strip=False):
        """Relay field and piston derivative of the full command at strip phase shadow_phase."""
        g = self.grid
        if self.along:
            ramp = (
                2
                * np.pi
                * g.config.bright_carrier
                * np.where(g.shadow, g.pixel_x[:, None], g.pixel_x[None, :])
            )
        else:
            carrier = np.where(g.shadow, g.config.dark_carrier, g.config.bright_carrier)
            ramp = 2 * np.pi * carrier * g.pixel_x[None, :] * np.ones_like(g.pupil, dtype=float)
        ph = np.mod(ramp + shadow_phase * g.shadow, 2 * np.pi) * (1 + self.stroke)
        ph = self.smooth(ph)
        ps = self.smooth(g.piston_shape.astype(float)) if self.smooth_piston else g.piston_shape.astype(float)
        command = (g.bright if dark_strip else g.pupil) * np.exp(1j * ph)
        mask = g.iris(self.iris_radius, g.config.bright_carrier)
        return tuple(
            np.roll(self.held_coefficients(v) * mask, -self.carrier_index, axis=1)
            for v in (command, 1j * ps * command)
        )


def image(model, phi, mod, angles, side, dark_strip=False):
    """Detector image and piston tangent of one exposure, cropped to side x side pixels."""
    m, dm = model.c_modes(phi, dark_strip)
    from simulation import crop_detector

    I, J = model.sensor_modes(m, dm, mod, angles)
    return crop_detector(I, side), crop_detector(J, side)


def run(kind, sigma, stroke, nph=8, D=128, strip=8, q=0.125, dark=-0.125, radius=8.0, angles=128, mod=3.0):
    """Return the errors for one (kind, sigma, stroke) case (see the module docstring)."""
    cfg = Configuration(
        diameter_pixels=D,
        spider_pixels=strip,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=q,
        dark_carrier=dark,
        pupil_center_diameters=0.75,
    )
    base = ModalModel(cfg, radius)
    B = build_modal_basis(base, 'B', mod, angles, 4)['gram']
    jB = yj(*state(B, kind='D'))[1]
    ideal = (OrthogonalStripModel if kind == 'along' else ModalModel)(cfg, radius)
    Q = build_modal_basis(ideal, 'SLM', mod, angles, 4)['gram']
    jD = yj(*state(Q, kind='D'))[1]
    w = jD / np.sum(jD * jD)
    gB = np.sum(w * jB)
    M = Coupled(cfg, radius)
    M.sigma = sigma
    M.stroke = stroke
    M.along = kind == 'along'
    side = D * 4
    phis = np.linspace(0, 2 * np.pi, 2 * nph, endpoint=False)
    ims = [image(M, p, mod, angles, side) for p in phis]
    single = [100 * (gB / np.sum(w * yj(I, J)[1]) - 1) for I, J in ims]
    pair = []
    for k in range(nph):
        I = ims[k][0] + ims[k + nph][0]
        J = ims[k][1] + ims[k + nph][1]
        pair.append(100 * (gB / np.sum(w * yj(I, J)[1]) - 1))
    # coupled control: same smoothed phase map, strip amplitude zero; its own native readout and target
    dims = [image(M, p, mod, angles, side, True) for p in phis]
    Ic = sum(I for I, J in dims) / len(dims)
    Jc = sum(J for I, J in dims) / len(dims)
    jc = yj(Ic, Jc)[1]
    wc = jc / np.sum(jc * jc)
    gc = [np.sum(wc * yj(I, J)[1]) for I, J in dims]
    gref = float(np.mean(gc))
    single_c = [100 * (gref / np.sum(wc * yj(I, J)[1]) - 1) for I, J in ims]
    pair_c = []
    for k in range(nph):
        I = ims[k][0] + ims[k + nph][0]
        J = ims[k][1] + ims[k + nph][1]
        pair_c.append(100 * (gref / np.sum(wc * yj(I, J)[1]) - 1))
    ctrl = {
        'control_gain_spread_pct': float(100 * (max(gc) - min(gc)) / gref),
        'single_vs_control': [min(single_c), max(single_c)],
        'pair_vs_control': [min(pair_c), max(pair_c)],
        'control_vs_B_pct': float(100 * (gB / np.sum(w * jc) - 1)),
    }
    return {
        **ctrl,
        'kind': kind,
        'sigma_px': sigma,
        'stroke': stroke,
        'nph_pairs': nph,
        'single': [min(single), max(single)],
        'pair': [min(pair), max(pair)],
        'pair_values': pair,
        'single_values': single,
    }


if __name__ == '__main__':
    kind, sigma, stroke = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    os.makedirs('runs/s16', exist_ok=True)
    fn = f'runs/s16/pixel_coupling_{kind}_sig{sigma:g}_st{stroke:g}.json'
    if os.path.exists(fn):
        sys.exit()
    t = time.time()
    r = run(kind, sigma, stroke)
    r['wall_s'] = time.time() - t
    json.dump(r, open(fn, 'w'), indent=1)
    print(json.dumps({k: v for k, v in r.items() if 'values' not in k}))
