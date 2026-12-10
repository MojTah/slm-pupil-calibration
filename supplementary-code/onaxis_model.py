"""On-axis encoding model (used by unmodulated_light.py and pupil_contrast.py).

The bright pupil carries no carrier and passes a centred iris; only the strip is
deflected, by its own carrier. Built on the public modal operators of
slm-pupil-calibration v0.4.0. In this arrangement D coincides with B.
Importing this module needs SLM_CODE and creates ./runs.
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
import sys, json, time
import numpy as np
from simulation import Configuration
from modal_simulation import ModalModel, build_modal_basis


class OnAxis(ModalModel):
    """Modal model of the on-axis arrangement.

    strip_dir: 'x' tilts the strip across the strip, 'y' along it; the strip
    carrier is Configuration.dark_carrier.
    """
    strip_dir = 'x'

    def relay_modes(self, case, piston=0.0, shadow_phase=0.0):
        """Return (field, piston derivative) after the iris for case 'B', 'D' or 'C'."""
        g = self.grid
        if case in ('B', 'D'):
            return super().relay_modes('B', piston)
        q = g.config.dark_carrier
        coord = (
            g.pixel_x[:, None] * np.ones_like(g.pixel_x)[None, :]
            if self.strip_dir == 'y'
            else g.pixel_x[None, :] * np.ones_like(g.pixel_x)[:, None]
        )
        phase = piston * g.piston_shape + g.shadow * (2 * np.pi * q * coord + shadow_phase)
        command = g.pupil * np.exp(1j * phase)
        mask = g.iris(self.iris_radius, 0.0)
        return tuple(self.held_coefficients(v) * mask for v in (command, 1j * g.piston_shape * command))
