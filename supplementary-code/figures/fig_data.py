"""Main-paper data figures (Figs. 3, 5 and 7).

Fig. 3 reads the saved public-code analysis tables (phase-curves.csv, pairing-summary.csv,
transfer-summary.csv). Figs. 5 and 7 plot values printed in the paper's tables
(Supplement Tables S19, S20 and S18).
Usage: python fig_data.py ANALYSIS_DIR OUT_DIR
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

analysis, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        'font.size': 8.5,
        'axes.titlesize': 8.5,
        'legend.fontsize': 7.5,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
    }
)
BLUE, ORANGE, PURPLE, GREY = '#176b87', '#b05d20', '#804d9e', '#53565b'


def rows(name, **keys):
    """Rows of the CSV file ANALYSIS_DIR/name whose columns equal the given values."""
    with (analysis / name).open(newline='', encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in keys.items())]


# ---------------- Fig. 3: strip phase and pooling ----------------
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), layout='constrained')
for cmd, color, label in [
    ('original', ORANGE, r'Worked strip tilt $(-q,0)$'),
    ('orthogonal', BLUE, r'Strip tilt along the strip $(0,+q)$'),
]:
    case = cmd + '-15d-256'
    s = rows('transfer-summary.csv', case=case, readout='sampled_reference', target='B')
    assert len(s) == 1
    s = s[0]
    c = sorted(
        rows('phase-curves.csv', case=case, readout='sampled_reference', target='B'),
        key=lambda r: float(r['phase_rad']),
    )
    x = np.array([float(r['phase_rad']) for r in c])
    y = np.array([float(r['scale_error_percent']) for r in c])
    assert len(x) == 721 and np.all(np.diff(x) > 0)
    assert (
        y.min() >= float(s['coherent_min_percent']) - 1e-9
        and y.max() <= float(s['coherent_max_percent']) + 1e-9
    )
    ax[0].plot(x, y, color=color, lw=1.6, label=label + ', one exposure')
    ax[0].axhline(float(s['paired_percent']), color=color, ls='--', lw=1.0)
ax[0].plot([], [], color='.3', ls='--', lw=1.0, label=r'Exposures at $\phi$ and $\phi+\pi$ added')
ax[0].axhline(0, color='.75', lw=0.6)
ax[0].set(
    xlabel=r'Strip phase $\phi$',
    ylabel='Scale error vs opaque mask (%)',
    title='(a) Calibration error for each strip phase',
)
ax[0].set_xticks([0, np.pi, 2 * np.pi], ['0', r'$\pi$', r'$2\pi$'])
ax[0].legend(frameon=False, loc='upper left', fontsize=7)
ax[0].set_ylim(-1.7, 4.7)
p = sorted(rows('pairing-summary.csv', case='original-15d-256', target='B'), key=lambda r: float(r['kappa']))
k = np.array([float(r['kappa']) for r in p])
lo = np.array([float(r['coherent_min_percent']) for r in p])
hi = np.array([float(r['coherent_max_percent']) for r in p])
assert k[0] == 0 and k[-1] == 1
ax[1].fill_between(k, lo, hi, color=ORANGE, alpha=0.18, lw=0)
ax[1].plot(k, lo, 'o-', ms=2.5, color=ORANGE, lw=1)
ax[1].plot(k, hi, 'o-', ms=2.5, color=ORANGE, lw=1)
ax[1].axhline(0, color='.75', lw=0.6)
ax[1].annotate(
    'ideal pair\n' + r'$+0.08\%$',
    xy=(0, lo[0]),
    xytext=(0.18, 1.6),
    fontsize=7,
    arrowprops=dict(arrowstyle='->', lw=0.7, color='.3'),
)
ax[1].annotate(
    'one exposure',
    xy=(1, hi[-1]),
    xytext=(0.55, 2.6),
    fontsize=7,
    arrowprops=dict(arrowstyle='->', lw=0.7, color='.3'),
)
ax[1].set(
    xlabel=r'Residual coherence $\kappa$ of the exposure pair',
    ylabel='Scale error range (%)',
    title='(b) Imperfect pairs (worked strip tilt)',
)
for a in ax:
    a.grid(alpha=0.2)
fig.savefig(out / 'strip-phase.pdf')
fig.savefig(out / 'strip-phase.png', dpi=200)

# ---------------- Fig. 5: strip commands, bright tilt and on axis ----------------
# Supplement Tables S19 (bright-pupil tilt) and S20 (on axis); 6D/128, native D-built vector.
bright = [
    ('untilted', None, (-3.78, 11.12), 0.637),
    (r'$(-q/2,0)$, 16$p$', 16, (-20.69, 34.43), 0.161),
    (r'$(-q,0)$, 8$p$ (worked)', 8, (-1.45, 2.89), 0.073),
    (r'$(-2q,0)$, 4$p$', 4, (-0.82, 1.54), 0.007),
    (r'$(-4q,0)$, 2$p$', 2, (-0.24, 0.89), 0.006),
    (r'$(0,+q)$, along strip', 'o', (-0.085, -0.060), -0.073),
]
onaxis = {
    16: ((-42.9, 592.0), 3.97),
    8: ((-1.71, 8.26), 0.693),
    4: ((-0.33, 1.76), 0.146),
    2: ((0.07, 0.36), 0.069),
    'o': ((-0.26, 0.31), 0.024),
}
fig, ax = plt.subplots(1, 1, figsize=(6.6, 2.75), layout='constrained')
n = len(bright)
for i, (name, key, (a, b), pair) in enumerate(bright):
    yb = n - 1 - i
    ax.plot([a, b], [yb + 0.15, yb + 0.15], color=ORANGE, lw=4, solid_capstyle='butt', alpha=0.55)
    ax.plot([a, b], [yb + 0.15, yb + 0.15], '|', color=ORANGE, ms=7, mew=1.2)
    ax.plot(pair, yb + 0.15, 'D', color=ORANGE, ms=4)
    if key in onaxis:
        (c, d), pp = onaxis[key]
        ax.plot([c, d], [yb - 0.15, yb - 0.15], color=PURPLE, lw=4, solid_capstyle='butt', alpha=0.45)
        ax.plot(pp, yb - 0.15, 'D', color=PURPLE, ms=4)
    else:
        ax.text(
            0.15, yb - 0.17, 'on axis: no mask (strip not deflected)', fontsize=7, va='center', color=PURPLE
        )
ax.set_xscale('symlog', linthresh=1, linscale=1)
ax.set_xlim(-60, 800)
ax.set_xticks([-50, -10, -1, 0, 1, 10, 100, 500], ['-50', '-10', '-1', '0', '1', '10', '100', '500'])
ax.set_yticks(range(n), [b[0] for b in bright][::-1])
ax.axvline(0, color='.6', lw=0.6)
ax.set_xlabel('Scale error vs opaque mask (%)  (linear between -1 and 1, logarithmic outside)')
ax.plot([], [], color=ORANGE, lw=4, alpha=0.55, label='Bright-pupil tilt: one exposure, all strip phases')
ax.plot([], [], 'D', color=ORANGE, ms=4, label='Bright-pupil tilt: pooled pair')
ax.plot([], [], color=PURPLE, lw=4, alpha=0.45, label='Bright pupil on axis: one exposure')
ax.plot([], [], 'D', color=PURPLE, ms=4, label='Bright pupil on axis: pooled pair')
fig.legend(frameon=False, fontsize=7.5, loc='outside upper center', ncol=2)
ax.grid(alpha=0.2, axis='x')
fig.savefig(out / 'strip-commands.pdf')
fig.savefig(out / 'strip-commands.png', dpi=200)

# ---------------- Fig. 7: error terms ----------------
# Magnitudes from the error-term table (Supplement Table S18); worked geometry, bright-pupil tilt.
terms = [  # label, magnitude (% or pp), group
    ('One exposure, worst strip phase', 2.78, 'slm'),
    ('Single-mode reconstructor built from one exposure', 19.4, 'slm'),
    (r'One exposure, conjugate order $c^2=10^{-3}$', 7.39, 'slm'),
    (r'Imperfect pair, $\kappa=0.1$ (worst)', 0.29, 'slm'),
    ('Ideal pair: pooled residual', 0.08, 'pair'),
    ('of which: dilution by strip power (+)', 0.149, 'pair'),
    (r'of which: tilt/iris term ($-$)', 0.069, 'pair'),
    (r'Unmodulated light, $\eta=1/700$ (shift)', 0.10, 'bench'),
    (r'Conjugate order $c^2=10^{-3}$, pair (shift)', 0.015, 'bench'),
    (r'Target-iris radius $\pm0.02\lambda/D$ (shift)', 0.71, 'bench'),
    (r'Target-iris center $0.1\lambda/D$ (shift)', 0.53, 'bench'),
    (r'Finite poke $h=0.1$ rad (bias)', 0.168, 'cal'),
    (r'Calibration photons, $10^{10}$ ($R_{\rm loc}$)', 0.34, 'cal'),
    (r'Calibration photons, $10^{12}$ ($R_{\rm loc}$)', 0.13, 'cal'),
    ('Domain size and iris convention (spread)', 0.04, 'num'),
]
colors = {'slm': ORANGE, 'pair': BLUE, 'bench': PURPLE, 'cal': GREY, 'num': '#9aa0a6'}
names = {
    'slm': 'Strip interference (removed by pooling)',
    'pair': 'Left after ideal pooling',
    'bench': 'Bench terms not removed by pooling',
    'cal': 'Calibration method (any target)',
    'num': 'Numerical',
}
fig, ax = plt.subplots(1, 1, figsize=(6.6, 3.35), layout='constrained')
for i, (label, v, g) in enumerate(terms):
    ax.barh(len(terms) - 1 - i, v, color=colors[g], height=0.62)
    x = 0.08 * 1.08 if 0.06 < v < 0.08 else v * 1.08  # keep the label clear of the dashed line
    lab = f'{v:.2f}' if v < 1 and len(f'{v:g}') < 4 else f'{v:g}'  # 0.10, not 0.1
    ax.text(x, len(terms) - 1 - i, lab, va='center', fontsize=7)
ax.set_yticks(range(len(terms)), [t[0] for t in terms][::-1], fontsize=7)
ax.set_xscale('log')
ax.set_xlim(0.01, 60)
ax.axvline(0.08, color=BLUE, ls='--', lw=0.8)
ax.set_xlabel('Magnitude of scale error or shift (% or percentage points)')
from matplotlib.patches import Patch

ax.legend(
    handles=[Patch(color=colors[g], label=names[g]) for g in names],
    frameon=False,
    fontsize=7,
    loc='center right',
    bbox_to_anchor=(1.0, 0.585),
)
ax.set_xticks(
    [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50],
    ['0.01', '0.02', '0.05', '0.1', '0.2', '0.5', '1', '2', '5', '10', '20', '50'],
)
ax.grid(alpha=0.2, axis='x')
fig.savefig(out / 'error-terms.pdf')
fig.savefig(out / 'error-terms.png', dpi=200)
print('wrote', out)
