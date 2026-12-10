"""Dark-to-bright ratio of the filtered pupil image.

Paper: Supplement S16, Table S26; main Sec. 4.

Mean intensity over the strip pixels divided by the mean over the bright pixels,
from the pupil-plane Gram of the public operators (no modulation), for the
opaque target B, its central half, the leak increment <I_S>_strip / <I_D>_bright
and the pooled pair; five geometries (D, strip, iris radius) and both strip tilts,
plus the on-axis arrangement.

Usage (from an empty folder, with SLM_CODE set):  python pupil_contrast.py
Output: runs/s16/pupil_contrast.json (also printed). Run time: about 3 min.
"""

import os, sys, json

# SLM_CODE: checkout of the public release slm-pupil-calibration v0.4.0 (commit 0c335a1).
CODE = os.environ['SLM_CODE']
for _p in (CODE, os.path.join(CODE, 'analysis'), os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, _p)
import numpy as np
from common import state
from simulation import Configuration, crop_detector
from modal_simulation import ModalModel, build_modal_basis
from orthogonal_carrier import OrthogonalStripModel

res = {}
for D, strip, R in [(128, 8, 8.0), (128, 8, 12.0), (128, 16, 8.0), (256, 16, 8.0), (128, 24, 8.0)]:
    cfg = Configuration(
        diameter_pixels=D,
        spider_pixels=strip,
        samples_per_pixel=1,
        domain_diameters=6,
        bright_carrier=0.125,
        dark_carrier=-0.125,
        pupil_center_diameters=0.75,
    )
    for lab, M in [('across', ModalModel), ('along', OrthogonalStripModel)]:
        m = M(cfg, R)
        g = m.grid
        sh = crop_detector(g.shadow.astype(float), D) > 0.5
        br = crop_detector(g.bright.astype(float), D) > 0.5
        Pb = build_modal_basis(ModalModel(cfg, R), 'B', 0.0, 1, 4)['pupil_gram']
        P = build_modal_basis(m, 'SLM', 0.0, 1, 4)['pupil_gram']
        IB = Pb[..., 0, 0].real
        ID = P[..., 0, 0].real
        IS = P[..., 2, 2].real
        r = lambda I: float(I[sh].mean() / I[br].mean())
        res[f'D{D} s{strip} R{R} {lab}'] = {
            'opaque_B': r(IB),
            'bright_only_D': r(ID),
            'leak_increment': float(IS[sh].mean() / ID[br].mean()),
            'pair': r(ID + IS),
            'inner_strip_opaque_B': float(
                IB[sh & (np.abs(np.arange(D) - D / 2 + 0.5)[None, :] < strip / 4)].mean() / IB[br].mean()
            ),
        }
        print(f'D{D} s{strip} R{R} {lab}', res[f'D{D} s{strip} R{R} {lab}'], flush=True)
from onaxis_model import OnAxis

cfg = Configuration(
    diameter_pixels=128,
    spider_pixels=8,
    samples_per_pixel=1,
    domain_diameters=6,
    bright_carrier=0.125,
    dark_carrier=-0.125,
    pupil_center_diameters=0.75,
)
m = OnAxis(cfg, 8.0)
g = m.grid
sh = crop_detector(g.shadow.astype(float), 128) > 0.5
br = crop_detector(g.bright.astype(float), 128) > 0.5
P = build_modal_basis(m, 'SLM', 0.0, 1, 4)['pupil_gram']
I = P[..., 0, 0].real + P[..., 2, 2].real
res['D128 s8 R8.0 on-axis, worked strip tilt'] = {'pair': float(I[sh].mean() / I[br].mean())}
print(res['D128 s8 R8.0 on-axis, worked strip tilt'])
os.makedirs('runs/s16', exist_ok=True)
json.dump(res, open('runs/s16/pupil_contrast.json', 'w'), indent=1)
