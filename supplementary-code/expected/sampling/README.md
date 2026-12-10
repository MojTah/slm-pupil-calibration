Outputs of the release script analysis/geometry-sweep/sweep.py (MojTah/slm-pupil-calibration, tag v0.4.0, commit 0c335a1) on the v0.4.0 operators, Linux, Python 3.13, NumPy 2.4.6, SciPy 1.17.1, 2026-11-28.
Fixed in the script: 6D domain, 1 sample per pixel, hard iris, pupil center 0.75 D, 4 modes; command-line defaults 128 angles, 360 strip phases, 3 lambda/D modulation.
p4.json:    sweep.py p4 128 8 0.25 8     (Table S12 "Both periods 4p", rerun; agrees to printed digits)
d256.json:  sweep.py d256 256 16 0.125 8 (Table S12 "D=256p", rerun; agrees to printed digits)
d256w.json: sweep.py d256w 256 16 0.0625 8 (Table S12 "D=256p, periods 16p", new)
