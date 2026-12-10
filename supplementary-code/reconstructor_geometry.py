"""Why the reconstructor built from one SLM exposure errs low.

Paper: Supplement S6.3; main Sec. 3.1.

Reads the 15D/256 detector Grams written by the reproduction workflow of
slm-pupil-calibration v0.4.0: original-15d-256.npz (fields G, K, S of the SLM
mask) and opaque-15d-256.npz (fields G, K of the opaque target B). Gram layout
gram[y, x, i, j] = <Z_i^* Z_j>. Over 72 strip phases it compares the tangent jC
of one exposure with the bright-only tangent jD (overlap, norm, cosine).

Usage:  SLM_DATA=<folder> python reconstructor_geometry.py
Output: runs/reconstructor_geometry.json (also printed). Run time: about 1 min.
"""

import json, os
import numpy as np

P = os.environ['SLM_DATA'].rstrip('/') + '/'
QC = np.load(P + 'original-15d-256.npz')['gram']
QB = np.load(P + 'opaque-15d-256.npz')['gram'][..., :2, :2]


def normalized_image(Q, a, phi, strip):
    """Flux-normalized detector image for piston a and strip phase phi (strip off if not strip)."""
    c, s = np.cos(a / 2), np.sin(a / 2)
    u = np.array([c, 2 * s, np.exp(1j * phi) if strip else 0.0], complex)[: Q.shape[-1]]
    I = np.einsum('i,yxij,j->yx', u.conj(), Q, u).real
    return I / I.sum()


def tangent(Q, phi=0.0, strip=True, h=1e-4):
    """Piston tangent of the normalized image by a central difference of step h."""
    return ((normalized_image(Q, h, phi, strip) - normalized_image(Q, -h, phi, strip)) / (2 * h)).ravel()


jD = tangent(QC, strip=False)
jB = tangent(QB, strip=False)
rows = []
for phi in np.linspace(0, 2 * np.pi, 72, endpoint=False):
    jC = tangent(QC, phi)
    dj = jC - jD
    rows.append(
        dict(
            phi=float(phi),
            e_B_percent=float(100 * ((jC @ jB) / (jC @ jC) - 1)),
            overlap=float((jD @ dj) / (jD @ jD)),
            norm2=float((dj @ dj) / (jD @ jD)),
            norm_increase=float((jC @ jC - jD @ jD) / (jD @ jD)),
            cosine=float((jD @ dj) / np.sqrt((jD @ jD) * (dj @ dj))),
        )
    )
out = dict(
    jB_minus_jD_rel_norm=float(np.linalg.norm(jB - jD) / np.linalg.norm(jD)),
    **{
        k + '_range': [min(r[k] for r in rows), max(r[k] for r in rows)]
        for k in ('e_B_percent', 'overlap', 'norm2', 'norm_increase', 'cosine')
    },
)
os.makedirs('runs', exist_ok=True)
json.dump(out, open('runs/reconstructor_geometry.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
