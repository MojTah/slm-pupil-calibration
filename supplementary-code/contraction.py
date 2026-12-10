"""Contraction of saved detector Grams with the manuscript equations (Supplement S2 and S6).

Gram layout: gram[y, x, i, j] = <Z_i^* Z_j>, with Z = (G, K, S): bright field,
its piston derivative and the leaked strip field.

Used as a library by phase_sensitivity.py. Run directly it prints the gain and
error tables of the sampled-reference readout:
    python contraction.py 15   # needs original-15d-256, opaque-15d-256 and common.npz
    python contraction.py 6    # needs original-6d-256, opaque-6d-256, orthogonal-6d-256
All files come from the release's reproduction workflow (SLM_DATA) together with
reference-6d-128.npz. common.npz is written by the release's reproduce_common_mask.py.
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
import sys
import numpy as np

P = DATA.rstrip('/') + '/'  # prefix of the data files


def load(name):
    """Load the detector Gram from SLM_DATA/name."""
    with np.load(P + name, allow_pickle=False) as z:
        return z['gram']


def contract(gram, w):
    """Return M0 = sum Q, M1 = sum w Q (3x3 each)."""
    return gram.sum(axis=(0, 1)), np.einsum('yx,yxij->ij', w, gram)


def uvec(a, phi, mode):
    """Field coefficients u and their piston derivative du for piston a and strip phase phi.

    mode 'D' drops the strip field; any other mode keeps it with phase phi.
    """
    c, s = np.cos(a / 2), np.sin(a / 2)
    if mode == 'D':
        u = np.array([c, 2 * s, 0.0], complex)
    else:
        u = np.array([c, 2 * s, np.exp(1j * phi)], complex)
    du = np.array([-0.5 * s, c, 0.0], complex)
    return u, du


def moments(M0, M1, a, phi=0.0, mode='C'):
    """mode: 'C' coherent, 'D' strip removed, 'P' ideal pair (cross terms removed)."""
    if mode == 'P':
        M0 = M0.copy()
        M1 = M1.copy()
        for M in (M0, M1):
            M[:2, 2] = 0
            M[2, :2] = 0
        mode_u = 'C'
    else:
        mode_u = mode
    u, du = uvec(a, phi, mode_u)
    F = (u.conj() @ M0 @ u).real
    W = (u.conj() @ M1 @ u).real
    dF = 2 * (u.conj() @ M0 @ du).real
    dW = 2 * (u.conj() @ M1 @ du).real
    r = W / F
    g = dW / F - W * dF / F**2
    return r, g, F


def gain_extrema(M0, M1, n=72000):
    """Min and max of the coherent gain over strip phase: grid search, then bounded refinement."""
    phis = np.linspace(0, 2 * np.pi, n, endpoint=False)
    g = np.array([moments(M0, M1, 0.0, p, 'C')[1] for p in phis])
    # refine with golden-section around grid argmin/argmax
    from scipy.optimize import minimize_scalar

    def gf(p):
        return moments(M0, M1, 0.0, p, 'C')[1]

    i0, i1 = np.argmin(g), np.argmax(g)
    d = 2 * np.pi / n
    rmin = minimize_scalar(
        gf, bounds=(phis[i0] - 2 * d, phis[i0] + 2 * d), method='bounded', options={'xatol': 1e-12}
    )
    rmax = minimize_scalar(
        lambda p: -gf(p),
        bounds=(phis[i1] - 2 * d, phis[i1] + 2 * d),
        method='bounded',
        options={'xatol': 1e-12},
    )
    return rmin.fun, rmin.x, -rmax.fun, rmax.x


def report(label, gramC, gramB, w):
    """Print gains, coherent and pair errors, zero offsets and finite-poke biases for one Gram pair."""
    M0C, M1C = contract(gramC, w)
    M0B, M1B = contract(gramB, w)
    assert np.allclose(M0B[2], 0) and np.allclose(M0B[:, 2], 0), 'B gram has strip entries'
    rB, gB, FB = moments(M0B, M1B, 0.0, 0.0, 'D')
    rD, gD, FD = moments(M0C, M1C, 0.0, 0.0, 'D')
    rP, gP, FP = moments(M0C, M1C, 0.0, 0.0, 'P')
    gmin, pmin, gmax, pmax = gain_extrema(M0C, M1C)
    eB = sorted([100 * (gB / gmin - 1), 100 * (gB / gmax - 1)])
    eD = sorted([100 * (gD / gmin - 1), 100 * (gD / gmax - 1)])
    pS = M0C[2, 2].real / FP
    print(f'== {label}')
    print(f'  g_B={gB:.10f} g_D={gD:.10f} g_pair={gP:.10f} g_Cmin={gmin:.10f} g_Cmax={gmax:.10f}')
    print(f'  e_B coherent [{eB[0]:.5f}, {eB[1]:.5f}] %   e_B pair {100*(gB/gP-1):.6f} %')
    print(f'  e_D coherent [{eD[0]:.5f}, {eD[1]:.5f}] %   e_D pair {100*(gD/gP-1):.6f} %')
    print(f'  g_B/g_D-1 = {100*(gB/gD-1):.8f} %   p_S = {100*pS:.6f} %  p_S/(1-p_S) = {100*pS/(1-pS):.6f} %')
    # raw zero offsets b_B(phi) = r_C(0,phi) - r_B(0)
    phis = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    b = np.array([moments(M0C, M1C, 0.0, p, 'C')[0] for p in phis]) - rB
    print(
        f'  b_B interval [{b.min():.6f}, {b.max():.6f}] rad, span {b.max()-b.min():.6f}, pair offset {rP-rB:.6f}, D offset {rD-rB:.6f}'
    )
    # transfer contribution over 201 pistons
    pist = np.linspace(-1, 1, 201)
    rBa = np.array([moments(M0B, M1B, a, 0.0, 'D')[0] for a in pist])
    TB = rBa - rB
    for name, gC in [
        ('phase0', moments(M0C, M1C, 0.0, 0.0, 'C')[1]),
        ('min', gmin),
        ('max', gmax),
        ('pair', gP),
    ]:
        delta = TB * (1 / gC - 1 / gB)
        print(f'  max|delta_B| ({name}) = {1e3*np.max(np.abs(delta)):.4f} mrad')
    # finite-poke bias for ideal pair at h=0.1
    for h in (0.1, 0.2):
        gh = (moments(M0C, M1C, h, 0.0, 'P')[0] - moments(M0C, M1C, -h, 0.0, 'P')[0]) / (2 * h)
        print(f'  pair secant h={h}: e_B = {100*(gB/gh-1):.5f} %')
    return gB, gD, gP, gmin, gmax


if __name__ == '__main__':
    with np.load(P + 'reference-6d-128.npz', allow_pickle=False) as z:
        w = z['weights']
    print('weights: shape', w.shape, 'sum', w.sum())
    what = sys.argv[1] if len(sys.argv) > 1 else '15'
    if what == '15':
        gC = load('original-15d-256.npz')
        gB = load('opaque-15d-256.npz')
        # hermiticity check
        print('max |Q - Q^H| =', np.max(np.abs(gC - np.conj(np.swapaxes(gC, -1, -2)))))
        report('original 15D/256 sampled-reference, target B (centered)', gC, gB, w)
        # common-support B
        with np.load(P + 'common.npz', allow_pickle=False) as z:
            I, J = z['image'], z['tangent']
        F = I.sum()
        g_common = (w * J).sum() / F - (w * I).sum() * J.sum() / F**2
        print(f'  common-support g_B = {g_common:.10f}')
        M0C, M1C = contract(gC, w)
        gD = moments(M0C, M1C, 0, 0, 'D')[1]
        gP = moments(M0C, M1C, 0, 0, 'P')[1]
        print(f'  common: g_B/g_D-1 = {100*(g_common/gD-1):.8f} %, pair = {100*(g_common/gP-1):.7f} %')
        # native 15D vector and quadrant vector (Supplement Table S13 rows 2-3)
        I_D = gC[..., 0, 0].real
        J_D = 2 * gC[..., 0, 1].real
        F = I_D.sum()
        jD = J_D / F - I_D * J_D.sum() / F**2
        w_nat = jD / np.sum(jD**2)
        report('original 15D/256 native-15D vector, target B', gC, gB, w_nat)
        side = gC.shape[0]
        quad = np.broadcast_to(np.sign(np.arange(side) + 0.5 - side / 2)[None, :], (side, side)).astype(float)
        print('  raw quadrant D slope =', np.sum(quad * jD))
        w_q = quad / np.sum(quad * jD)
        report('original 15D/256 quadrant vector, target B', gC, gB, w_q)
        # state-built single-mode reconstructor from coherent image (Supplement Table S15, S6.3)
        I_B = gB[..., 0, 0].real
        J_B = 2 * gB[..., 0, 1].real
        FB = I_B.sum()
        jB = J_B / FB - I_B * J_B.sum() / FB**2
        vals = []
        for phi in np.linspace(0, 2 * np.pi, 1800, endpoint=False):
            u, du = uvec(0.0, phi, 'C')
            I = np.einsum('i,yxij,j->yx', u.conj(), gC, u).real
            J = 2 * np.einsum('i,yxij,j->yx', u.conj(), gC, du).real
            F = I.sum()
            jC = J / F - I * J.sum() / F**2
            vals.append(100 * (np.sum(jC * jB) / np.sum(jC**2) - 1))
        print(f'  state-built coherent e_B at 15D: [{min(vals):.4f}, {max(vals):.4f}] %')
        # pair-built
        I = gC[..., 0, 0].real + gC[..., 2, 2].real
        J = 2 * gC[..., 0, 1].real
        F = I.sum()
        jP = J / F - I * J.sum() / F**2
        print(f'  pair-built e_B at 15D: {100*(np.sum(jP*jB)/np.sum(jP**2)-1):.5f} %')
    elif what == '6':
        gC = load('original-6d-256.npz')
        gB = load('opaque-6d-256.npz')
        gO = load('orthogonal-6d-256.npz')
        print('bright 2x2 blocks identical:', np.array_equal(gC[..., :2, :2], gO[..., :2, :2]))
        report('original 6D/256 sampled-reference', gC, gB, w)
        report('orthogonal 6D/256 sampled-reference', gO, gB, w)
        # state-built at 6D (Supplement Table S15 row 3), 720 phases
        I_B = gB[..., 0, 0].real
        J_B = 2 * gB[..., 0, 1].real
        FB = I_B.sum()
        jB = J_B / FB - I_B * J_B.sum() / FB**2
        for lab, g in (('original', gC), ('orthogonal', gO)):
            vals = []
            for phi in np.linspace(0, 2 * np.pi, 720, endpoint=False):
                u, du = uvec(0.0, phi, 'C')
                I = np.einsum('i,yxij,j->yx', u.conj(), g, u).real
                J = 2 * np.einsum('i,yxij,j->yx', u.conj(), g, du).real
                F = I.sum()
                jC = J / F - I * J.sum() / F**2
                vals.append(100 * (np.sum(jC * jB) / np.sum(jC**2) - 1))
            print(f'  state-built coherent e_B at 6D ({lab}): [{min(vals):.4f}, {max(vals):.4f}] %')
            I = g[..., 0, 0].real + g[..., 2, 2].real
            J = 2 * g[..., 0, 1].real
            F = I.sum()
            jP = J / F - I * J.sum() / F**2
            print(f'  pair-built e_B at 6D ({lab}): {100*(np.sum(jP*jB)/np.sum(jP**2)-1):.5f} %')
        # native 6D D-built fixed vector (Supplement Table S15 rows 1-2)
        I_D = gC[..., 0, 0].real
        J_D = 2 * gC[..., 0, 1].real
        F = I_D.sum()
        jD = J_D / F - I_D * J_D.sum() / F**2
        w_nat = jD / np.sum(jD**2)
        report('original 6D/256 native-6D vector', gC, gB, w_nat)
        report('orthogonal 6D/256 native-6D vector', gO, gB, w_nat)
