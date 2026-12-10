"""Slope of the scale error with strip phase (diagnostic, not quoted in the paper).

Contracts the 15D/256 and 6D/256 Grams with the sampled-reference readout and
prints the error range and its largest slope with strip phase (7200 phases).

Usage:  SLM_CODE=<release checkout> SLM_DATA=<folder> python phase_sensitivity.py
SLM_DATA must hold reference-6d-128.npz, original-15d-256.npz, opaque-15d-256.npz,
original-6d-256.npz and opaque-6d-256.npz. Output is printed only; the paper's
run is in expected/phase_sensitivity.txt. Run time: seconds.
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
import sys, numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import contraction as R

w = np.load(R.P + 'reference-6d-128.npz')['weights']
for tag, cf, bf in [
    ('15D', 'original-15d-256.npz', 'opaque-15d-256.npz'),
    ('6D', 'original-6d-256.npz', 'opaque-6d-256.npz'),
]:
    gC = R.load(cf)
    gB = R.load(bf)
    M0C, M1C = R.contract(gC, w)
    M0B, M1B = R.contract(gB, w)
    gb = R.moments(M0B, M1B, 0, 0, 'D')[1]
    ph = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    g = np.array([R.moments(M0C, M1C, 0, p, 'C')[1] for p in ph])
    e = 100 * (gb / g - 1)
    de = np.gradient(e, ph)
    print(
        tag,
        'e range',
        e.min(),
        e.max(),
        'max|de/dphi| pp/rad',
        np.abs(de).max(),
        'pp/deg',
        np.abs(de).max() * np.pi / 180,
        'phase0 e',
        e[0],
    )
