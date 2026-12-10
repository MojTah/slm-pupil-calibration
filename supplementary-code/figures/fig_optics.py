"""Main-paper Figs. 1 and 2.

Fig. 1: optical layout (schematic, not to scale) and the three pupil cases B, D, C.
Fig. 2: what the SLM writes, the focal-plane intensity at the relay iris and the pupil
after the iris, for the bright-pupil tilt and the on-axis encoding. Fig. 2 is a single
FFT illustration with the paper's geometry (D = 128p, strip 8p, q = 0.125/p,
iris radius 8 lambda/D, strip phase 0, no modulation or pyramid); the paper's
numbers come from the public-code operators, not from this script.
Usage: python fig_optics.py OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans'})
INK, BRIGHT, STRIP, AXIS, IRIS = '#263744', '#176b87', '#c0622a', '#8a8f94', '#2a9d8f'

# ---------------- Fig. 1: layout ----------------
fig = plt.figure(figsize=(6.6, 3.55))
ax = fig.add_axes([0.0, 0.40, 1.0, 0.60])
ax.set(xlim=(-1.0, 17.0), ylim=(-1.75, 1.75))
ax.axis('off')
ax.plot([-0.6, 16.4], [0, 0], color=AXIS, lw=0.5, ls=(0, (4, 3)))
# SLM (drawn in transmission)
ax.add_patch(Rectangle((-0.12, -1.0), 0.24, 2.0, fc='#dfe7ec', ec=INK, lw=0.8))
ax.text(0, 1.18, 'SLM\n(pupil plane)', ha='center', va='bottom', fontsize=7)
ax.annotate('', xy=(-0.15, 0.5), xytext=(-0.6, 0.5), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8))
ax.annotate('', xy=(-0.15, -0.5), xytext=(-0.6, -0.5), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.8))


def lens(x, h=1.15, label=None):
    """Draw a lens at x with half-height h and an optional label."""
    ax.add_patch(matplotlib.patches.Ellipse((x, 0), 0.22, 2 * h, fc='#eef3f6', ec=INK, lw=0.8))
    if label:
        ax.text(x, -h - 0.12, label, ha='center', va='top', fontsize=7)


lens(2.0, label='L1')
lens(7.0, label='L2')
lens(11.0, label='L3')
lens(14.0, label='L4')
# bright beam: tilted up after SLM, focuses at +0.55 in the iris plane
yb, ys = 0.55, -0.55
for y0 in (0.9, -0.9):
    ax.plot([0.12, 2.0], [y0, y0 + 0.12 * np.sign(1)], color=BRIGHT, lw=1)
    ax.plot([2.0, 4.0], [y0 + 0.12, yb], color=BRIGHT, lw=1)
    ax.plot([4.0, 7.0], [yb, -y0 + 0.12], color=BRIGHT, lw=1)
    ax.plot([7.0, 9.0], [-y0 + 0.12, -y0], color=BRIGHT, lw=1)
# strip light: tilted down, focuses at -0.55 and is stopped
for y0 in (0.06, -0.06):
    ax.plot([0.12, 2.0], [y0, y0 - 0.2], color=STRIP, lw=1, ls=(0, (3, 1.5)))
    ax.plot([2.0, 3.98], [y0 - 0.2, ys], color=STRIP, lw=1, ls=(0, (3, 1.5)))
# iris plane
ax.plot([4, 4], [-1.3, 0.33], color=INK, lw=2.2)
ax.plot([4, 4], [0.77, 1.22], color=INK, lw=2.2)
ax.plot(4, yb, 'o', ms=4, color=BRIGHT)
ax.plot(4, ys, 'o', ms=4, color=STRIP)
ax.plot(4, 0, 'o', ms=3, mfc='w', mec=AXIS)
ax.text(
    4.72,
    yb - 0.10,
    'bright order passes\n' + r'($16\lambda/D$ off axis)',
    fontsize=6.0,
    va='center',
    color=BRIGHT,
)
ax.text(
    4.12,
    ys - 0.05,
    'strip order stopped\n' + r'($32\lambda/D$ from bright)',
    fontsize=6.0,
    va='center',
    color=STRIP,
)
ax.text(
    4.12,
    0.0,
    'axis: zero order stopped',
    fontsize=6.0,
    va='center',
    color=AXIS,
    bbox=dict(fc='w', ec='none', pad=0.3),
)
ax.text(4, 1.30, 'relay iris, radius $8\\lambda/D$\n(focal plane)', ha='center', va='bottom', fontsize=7)
# modulation mirror
ax.add_patch(Rectangle((8.9, -1.0), 0.2, 2.0, fc='#e6e1ef', ec=INK, lw=0.8))
ax.text(9, 1.18, 'modulation\n(pupil plane)', ha='center', va='bottom', fontsize=7)
ax.text(9, -1.25, r'circle, radius $3\lambda/D$', ha='center', va='top', fontsize=6.5)
for y0 in (0.9, -0.9):
    ax.plot([9.1, 11.0], [y0, y0], color=BRIGHT, lw=1)
    ax.plot([11.0, 12.5], [y0, 0], color=BRIGHT, lw=1)
    ax.plot([12.5, 14.0], [0, -y0 * 0.9], color=BRIGHT, lw=1)
    ax.plot([14.0, 16.0], [-y0 * 0.9, -y0 * 0.9 + np.sign(y0) * 0.15], color=BRIGHT, lw=1)
ax.add_patch(Polygon([[12.5, 0], [12.85, 0.45], [12.85, -0.45]], closed=True, fc='#f3eadf', ec=INK, lw=0.8))
ax.text(12.65, 1.18, 'pyramid\n(focal plane)', ha='center', va='bottom', fontsize=7)
ax.add_patch(Rectangle((16.0, -1.0), 0.2, 2.0, fc='#e9ece9', ec=INK, lw=0.8))
ax.text(16.1, 1.18, 'detector', ha='center', va='bottom', fontsize=7)
ax.text(16.1, -1.25, 'four pupil\nimages', ha='center', va='top', fontsize=6.5)
# legend
ax.plot([0.4, 0.9], [-1.55, -1.55], color=BRIGHT, lw=1)
ax.text(1.0, -1.55, 'bright pupil (tilt $+q$)', fontsize=6.5, va='center')
ax.plot([3.8, 4.3], [-1.55, -1.55], color=STRIP, lw=1, ls=(0, (3, 1.5)))
ax.text(4.4, -1.55, r'strip (tilt $-q$, strip phase $\phi$)', fontsize=6.5, va='center')
# cases
for i, (name, fill, detail) in enumerate(
    [
        ('B: opaque target', '#ffffff', 'strip opaque; no tilt;\ncentered iris'),
        ('D: tilt-only control', '#ffffff', 'strip opaque; bright tilt $+q$;\noff-axis iris'),
        ('C: SLM mask', STRIP, 'bright tilt $+q$; strip tilt $-q$\nand strip phase $\\phi$; off-axis iris'),
    ]
):
    a = fig.add_axes([0.03 + i * 0.33, 0.0, 0.28, 0.38])
    a.set(xlim=(-1.7, 1.7), ylim=(-1.85, 1.6), aspect='equal')
    a.axis('off')
    pupil = Circle((0, 0.25), 1, fc='#bed1dc', ec=INK, lw=0.8)
    a.add_patch(pupil)
    st = Rectangle((-1 / 16, -0.8), 1 / 8, 2.1, fc=fill, ec='none')
    st.set_clip_path(pupil)
    a.add_patch(st)
    a.text(-0.5, 0.25, '$-a/2$', ha='center', va='center', fontsize=8)
    a.text(0.5, 0.25, '$+a/2$', ha='center', va='center', fontsize=8)
    a.text(0, 1.38, name, ha='center', fontsize=8)
    a.text(0, -1.25, detail, ha='center', va='center', fontsize=6.6)
fig.savefig(out / 'layout.pdf')
fig.savefig(out / 'layout.png', dpi=200)

# ---------------- Fig. 2: SLM phase, focal plane, pupil after iris ----------------
D = 128
N = 1024
y, x = np.mgrid[-N // 2 : N // 2, -N // 2 : N // 2] + 0.5
pupil = (x**2 + y**2) <= (D / 2) ** 2
strip = pupil & (np.abs(x) < 4)
q = 0.125
fx = np.fft.fftshift(np.fft.fftfreq(N)) * D  # units of lambda/D
FX, FY = np.meshgrid(fx, fx)


def fields(onaxis):
    """Return the SLM phase, focal-plane intensity and filtered pupil for one arrangement."""
    qb = 0.0 if onaxis else q
    ph = np.where(strip, -2 * np.pi * q * x, 2 * np.pi * qb * x)
    E = np.where(pupil, np.exp(1j * ph), 0)
    F = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(E)))
    cx = qb * D
    iris = (FX - cx) ** 2 + FY**2 <= 8**2
    Eo = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F * iris)))
    return ph, F, cx, Eo


fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.75), gridspec_kw=dict(width_ratios=[1, 1.45, 1]))
lim = D / 2 + 6
ext = 40
for r, onaxis in enumerate([False, True]):
    ph, F, cx, Eo = fields(onaxis)
    a = axs[r, 0]
    a.imshow(
        np.where(pupil, np.mod(ph, 2 * np.pi), np.nan),
        cmap='twilight',
        vmin=0,
        vmax=2 * np.pi,
        extent=[-N / 2, N / 2, N / 2, -N / 2],
        interpolation='nearest',
    )
    a.set_xlim(-lim, lim)
    a.set_ylim(lim, -lim)
    a.set_xticks([])
    a.set_yticks([])
    a.plot([-4, -4, 4, 4, -4], [-62, 62, 62, -62, -62], color=STRIP, lw=0.8)
    a.text(
        -lim + 2,
        lim - 2,
        'bright region:\n' + ('flat' if onaxis else 'tilt $+q$, one phase\nwrap every 8 pixels'),
        fontsize=7,
        va='bottom',
        bbox=dict(fc='w', ec='none', alpha=0.8, pad=0.6),
    )
    a.text(
        lim - 2,
        -lim + 2,
        'strip: tilt $-q$\n+ strip phase $\\phi$',
        fontsize=7,
        va='top',
        ha='right',
        color=STRIP,
        bbox=dict(fc='w', ec='none', alpha=0.85, pad=0.6),
    )
    a = axs[r, 1]
    I = np.abs(F) ** 2
    I /= I.max()
    im = a.imshow(np.log10(I + 1e-9), cmap='magma', vmin=-7, vmax=0, extent=[fx[0], fx[-1], fx[-1], fx[0]])
    a.set_xlim(-ext, ext)
    a.set_ylim(-ext * 0.55, ext * 0.55)
    a.add_patch(Circle((cx, 0), 8, fill=False, ec='cyan', lw=1.1))
    a.text(
        cx,
        (-9.5 if onaxis else 9.5),
        'relay iris',
        color='cyan',
        ha='center',
        va=('top' if onaxis else 'bottom'),
        fontsize=7,
    )
    a.annotate(
        'strip order\n(stopped)',
        xy=(-16, 0),
        xytext=(-27, 14),
        color='w',
        ha='center',
        fontsize=7,
        arrowprops=dict(arrowstyle='->', color='w', lw=0.6),
    )
    if not onaxis:
        a.annotate(
            'axis: unmodulated light\nlands here (stopped)',
            xy=(0, -1),
            xytext=(-6, -15.5),
            color='w',
            ha='center',
            fontsize=7,
            arrowprops=dict(arrowstyle='->', color='w', lw=0.6),
        )
    else:
        a.annotate(
            'axis: unmodulated light\nlands inside the iris',
            xy=(0, 2),
            xytext=(22, 14.5),
            color='w',
            ha='center',
            fontsize=7,
            arrowprops=dict(arrowstyle='->', color='w', lw=0.6),
        )
    a.set_xlabel(r'focal-plane $x$ ($\lambda/D$)', fontsize=7)
    a.set_yticks([])
    a.tick_params(labelsize=7)
    a = axs[r, 2]
    Io = np.abs(Eo) ** 2
    Io /= np.percentile(Io[pupil & ~strip], 50)
    a.imshow(Io, cmap='gray', vmin=0, vmax=1.3, extent=[-N / 2, N / 2, N / 2, -N / 2])
    a.set_xlim(-lim, lim)
    a.set_ylim(lim, -lim)
    a.set_xticks([])
    a.set_yticks([])
    axs[r, 0].set_ylabel(
        (
            '(a) Bright-pupil tilt\n(this paper)'
            if not onaxis
            else '(b) Bright pupil on axis\n(earlier benches)'
        ),
        fontsize=7.5,
    )
for c, t in enumerate(['SLM phase (wrapped)', 'Focal plane, log intensity', 'Pupil after the iris']):
    axs[0, c].set_title(t, fontsize=7.5)
fig.tight_layout(h_pad=0.6, w_pad=0.6, rect=(0, 0.085, 1, 1))
p0 = axs[1, 1].get_position()
cax = fig.add_axes([p0.x0, 0.065, p0.width, 0.018])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=range(-7, 1))
cb.ax.set_xticklabels([r'$10^{%d}$' % k if k else '1' for k in range(-7, 1)], fontsize=7)
fig.text(
    p0.x0 - 0.012, 0.074, 'focal-plane intensity\n(relative to peak)', ha='right', va='center', fontsize=7
)
fig.savefig(out / 'focal-plane.pdf')
fig.savefig(out / 'focal-plane.png', dpi=200)
print('wrote', out)
