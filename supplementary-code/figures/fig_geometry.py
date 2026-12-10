"""Main-paper Fig. 6: single-exposure error against (q - q_s) s, the offset of the strip order from the iris center in units of 1/s.
Reads the JSON files written by strip_geometry_scan.py (expected/scan/ holds those used in the paper).
Usage: python fig_geometry.py SCAN_DIR OUT_DIR"""

import glob, json, sys
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

scan, out = Path(sys.argv[1]), Path(sys.argv[2])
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
BLUE, ORANGE, GREY = '#176b87', '#b05d20', '#53565b'
R = [json.load(open(f)) for f in sorted(glob.glob(str(scan / '*.json')))]
QB = 0.125
tilt = sorted([r for r in R if r['kind'] == 'across' and r['strip'] == 8], key=lambda r: -r['dark_carrier'])
width = sorted(
    [r for r in R if r['kind'] == 'across' and abs(r['dark_carrier'] + QB) < 1e-9], key=lambda r: r['strip']
)
assert all(r['strip'] % 2 == 0 for r in width)
along = sorted([r for r in R if r['kind'] == 'along'], key=lambda r: r['strip'])
assert len(tilt) >= 21 and len(width) == 7 and len(along) == 7

fig, ax = plt.subplots(
    1, 2, figsize=(6.6, 2.7), layout='constrained', gridspec_kw={'width_ratios': [1.35, 1]}
)
x = np.array([(QB - r['dark_carrier']) * 8 for r in tilt])
lo = np.array([r['coh'][0] for r in tilt])
hi = np.array([r['coh'][1] for r in tilt])
ax[0].fill_between(x, lo, hi, color=ORANGE, alpha=0.18, lw=0)
ax[0].plot(x, lo, '-', color=ORANGE, lw=1.2)
ax[0].plot(x, hi, '-', color=ORANGE, lw=1.2, label=r'8$p$ strip, tilt varied: one exposure')
ax[0].plot(x, [r['pair'] for r in tilt], '--', color=ORANGE, lw=1.0, label='same, two exposures added')
ax[0].plot(x, lo, '.', color=ORANGE, ms=2.2)
ax[0].plot(x, hi, '.', color=ORANGE, ms=2.2)
for r in width:
    if r['strip'] == 8:
        continue
    xx = (QB - r['dark_carrier']) * r['strip']
    ax[0].plot([xx, xx], r['coh'], color=GREY, lw=1.4)
    ax[0].plot([xx, xx], r['coh'], '_', color=GREY, ms=6, mew=1.4)
    ax[0].annotate(
        f"{r['strip']}$p$",
        (xx, r['coh'][0]),
        xytext=(5, -2),
        textcoords='offset points',
        ha='left',
        va='top',
        fontsize=6.5,
        color=GREY,
    )
ax[0].plot([], [], color=GREY, lw=1.4, label=r'worked tilt, width varied')
w = [r for r in tilt if abs(r['dark_carrier'] + QB) < 1e-9][0]
ax[0].plot([2, 2], w['coh'], color='k', lw=2.2, solid_capstyle='butt')
ax[0].annotate(
    'worked\ngeometry',
    (2, w['coh'][1]),
    xytext=(1.97, 44),
    ha='center',
    fontsize=6.5,
    arrowprops=dict(arrowstyle='-', color='k', lw=0.6),
)
ax[0].axhline(0, color='.75', lw=0.6)
ax[0].set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4])
ax[0].set(
    xlim=(0.85, 4.15),
    ylim=(-29, 60),
    xlabel=r'$(q-q_s)\,s$ (offset of the strip order in units of $1/s$)',
    ylabel='Scale error vs opaque mask (%)',
    title='(a) Single-exposure range against strip-order offset',
)
ax[0].legend(frameon=False, loc='upper right', fontsize=6.5, ncol=1, handlelength=1.6)

s_w = [r['strip'] for r in width]
ax[1].semilogy(
    s_w,
    [max(abs(v) for v in r['coh']) for r in width],
    'o-',
    color=ORANGE,
    ms=3.5,
    lw=1.2,
    label=r'worked tilt $(-q,0)$',
)
ax[1].semilogy(
    [r['strip'] for r in along],
    [max(abs(v) for v in r['coh']) for r in along],
    's-',
    color=BLUE,
    ms=3.5,
    lw=1.2,
    label=r'along-strip tilt $(0,+q)$',
)
ax[1].set_xticks(s_w)
ax[1].set(
    xlabel=r'Strip width $s$ (pixels)',
    ylabel='Largest |scale error|, one exposure (%)',
    title='(b) Strip width, two strip tilts',
    ylim=(0.02, 80),
)
ax[1].grid(alpha=0.2, axis='y', which='major')
ax[1].legend(frameon=False, loc='center right', fontsize=6.5)
fig.savefig(out / 'strip-geometry.pdf')
fig.savefig(out / 'strip-geometry.png', dpi=300)
print('wrote', out / 'strip-geometry.pdf')
