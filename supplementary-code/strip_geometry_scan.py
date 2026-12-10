"""Strip-width and strip-tilt scan of the commensurability (sinc-null) condition.

Paper: Supplement S15, Tables S22-S23; main Fig. 6.

Usage (from an empty folder, with SLM_CODE set):
    python strip_geometry_scan.py across|along STRIP_PX STRIP_CARRIER
STRIP_PX must be even. Same conventions as command_family.py (6D/128, hard iris,
native D vector, 360 phases). Writes runs/scan/<kind>_s<STRIP_PX>_q<CARRIER>.json
(the case is skipped if that file already exists). For "across" the file also
holds x = (0.125 - CARRIER) * STRIP_PX, the abscissa of Fig. 6. The cases used in
the paper are those in expected/scan/. Run time: about 40 s per case.
"""

import sys, json, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import command_family as cf
from orthogonal_carrier import OrthogonalStripModel

kind, strip, dark = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
os.makedirs('runs/scan', exist_ok=True)
fn = f'runs/scan/{kind}_s{strip}_q{dark:+.5f}.json'
if os.path.exists(fn):
    sys.exit()
t = time.time()
r = cf.run(dark, OrthogonalStripModel, strip=strip) if kind == 'along' else cf.run(dark, strip=strip)
r.update(
    kind=kind, strip=strip, wall_s=time.time() - t, x=(0.125 - dark) * strip if kind == 'across' else None
)
json.dump(r, open(fn, 'w'), indent=1)
