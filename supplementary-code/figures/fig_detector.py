"""Main-paper Fig. 4: where the strip interference acts on the detector (worked geometry, 6D/128, native readout).
Builds the detector Grams with the public operators of slm-pupil-calibration v0.4.0 (commit 0c335a1), as
command_family.py does, and plots (a) the piston signal of target B, (b) the interference part of the SLM
piston response at the strip phase of the largest single-exposure error, (c) the leaked strip power.
Usage: SLM_CODE=<checkout> python fig_detector.py OUT_DIR   (about 40 s; writes OUT_DIR/detector-signal.pdf/.png
and OUT_DIR/fig_detector.json with the numbers quoted in the caption and text)."""

import json, os, sys

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
for _p in (CODE, os.path.join(CODE, 'analysis')):
    sys.path.insert(0, _p)
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import yj, state, phases
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
cfg = Configuration(
    diameter_pixels=128,
    spider_pixels=8,
    samples_per_pixel=1,
    domain_diameters=6,
    bright_carrier=0.125,
    dark_carrier=-0.125,
    pupil_center_diameters=0.75,
)
B = build_modal_basis(ModalModel(cfg, 8.0), 'B', 3.0, 128, 4)['gram']
Q = build_modal_basis(ModalModel(cfg, 8.0), 'SLM', 3.0, 128, 4)['gram']
yB, jB = yj(*state(B, kind='D'))
yD, jD = yj(*state(Q, kind='D'))
w = jD / np.sum(jD * jD)
gB = np.sum(w * jB)
ph = phases(360)
tang = [yj(*state(Q, p))[1] for p in ph]
err = np.array([100 * (gB / np.sum(w * j) - 1) for j in tang])
norm2 = [np.sum((j - jD) ** 2) / np.sum(jD * jD) for j in tang]  # squared norm of the interference part
even = [
    (((j - jD) + (j - jD)[:, ::-1]) ** 2).sum() / (4 * ((j - jD) ** 2).sum()) for j in tang
]  # its even share under a left-right mirror
proj = [np.sum(jD * (j - jD)) / np.sum(jD * jD) for j in tang]  # its projection on the response
del tang
pw = ph[int(np.argmax(err))]  # strip phase of the largest single-exposure error
jC = yj(*state(Q, pw))[1]
dj = jC - jD  # interference part of the SLM piston response
gg, ss, gs = Q[..., 0, 0].real, Q[..., 2, 2].real, Q[..., 0, 2]
core = np.abs(jB) > 0.1 * np.abs(jB).max()
# band three strip widths (24 pixels) wide around each of the two strip-image columns
x = np.arange(jB.shape[1])
half = x.size // 2
prof = ss.sum(0)
xc = [np.sum(x[:half] * prof[:half]) / prof[:half].sum(), np.sum(x[half:] * prof[half:]) / prof[half:].sum()]
band = np.minimum(np.abs(x - xc[0]), np.abs(x - xc[1])) < 12
t_ = 12 / 64  # chord band of half-width 12 in a pupil image of radius 64
mirror = lambda f: float(
    (((f + f[:, ::-1]) / 2) ** 2).sum() / (f**2).sum()
)  # even share under a left-right mirror
num = dict(
    strip_phase_deg=float(np.degrees(pw)),
    single_exposure_pct=[float(err.min()), float(err.max())],
    dj_over_jD_norm=float(np.linalg.norm(dj) / np.linalg.norm(jD)),
    dj_energy_fraction_in_core=float((dj[core] ** 2).sum() / (dj**2).sum()),
    core_pixel_fraction_of_detector=float(core.mean()),
    core_pixel_fraction_of_pupil_images=float(core.sum() / (yB > 0.01 * yB.max()).sum()),
    total_flux_modulation_pct=float(100 * 2 * abs(gs.sum()) / gg.sum()),
    peak_cross_term_over_peak_bright=float(np.max(2 * np.abs(gs)) / gg.max()),
    pS_pct=float(100 * ss.sum() / (gg + ss).sum()),
    dj_norm2_over_jD_norm2_range=[float(min(norm2)), float(max(norm2))],
    dj_projection_on_jD_range=[float(min(proj)), float(max(proj))],
    band_half_width_px=12,
    band_area_fraction_of_pupil_image=float(2 / np.pi * (np.arcsin(t_) + t_ * np.sqrt(1 - t_**2))),
    band_share_signal=float((jB[:, band] ** 2).sum() / (jB**2).sum()),
    band_share_interference=float((dj[:, band] ** 2).sum() / (dj**2).sum()),
    band_share_leaked_power=float(ss[:, band].sum() / ss.sum()),
    band_share_bright_power=float(gg[:, band].sum() / gg.sum()),
    signal_even_share_under_mirror=mirror(jB),
    dj_even_share_under_mirror_range=[float(min(even)), float(max(even))],
)
json.dump(num, open(out / 'fig_detector.json', 'w'), indent=1)
print(json.dumps(num, indent=1))

plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 8.5, 'pdf.fonttype': 42})
c = slice(40, 472)
scale = 1e6  # normalized-intensity derivative in units of 1e-6 per rad
vmax = scale * np.abs(jB[c, c]).max()
fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.45), layout='constrained')
panels = [
    (scale * jB[c, c], '(a) Piston signal, target B', 'RdBu_r', -vmax, vmax, r'$10^{-6}$ per rad'),
    (scale * dj[c, c], '(b) Interference part, SLM mask', 'RdBu_r', -vmax, vmax, r'$10^{-6}$ per rad'),
    (
        np.log10(ss[c, c] / gg.max()),
        '(c) Leaked strip power',
        'magma',
        -6,
        -2,
        r'$\log_{10}$ (relative to peak bright)',
    ),
]
for a, (img, title, cmap, lo, hi, unit) in zip(ax, panels):
    im = a.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin='lower', interpolation='nearest')
    a.set_title(title)
    a.set_xticks([])
    a.set_yticks([])
    cb = fig.colorbar(
        im, ax=a, fraction=0.046, pad=0.02, shrink=0.9, extend='min' if cmap == 'magma' else 'neither'
    )  # (c): 0.6% of the panel pixels lie below 1e-6
    cb.set_label(unit, fontsize=7)
    cb.ax.tick_params(labelsize=7)
ax[0].plot([56, 184], [24, 24], color='k', lw=1.2, solid_capstyle='butt')  # scale bar: one pupil diameter
ax[0].text(192, 24, r'$D$', va='center', ha='left', fontsize=7)
fig.savefig(out / 'detector-signal.pdf')
fig.savefig(out / 'detector-signal.png', dpi=300)
print('wrote', out / 'detector-signal.pdf')
