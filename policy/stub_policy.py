"""A do-nothing policy for testing the evaluator pipeline (not for scoring).

Every step it returns the same valid legacy 20-value action: both arms held at the first
commanded pose of the official demos, both grippers open, all four wheels zero (no base
motion). Built with policy.adapter.to_action20 and checked by validate_action.

HOME pose: actions[0][:14] of batch 1 ChamberServiceTask_1793172869923601 (data/demo_3),
rounded to 4 decimals; batch 2 ChamberServiceTask_1792554403175855 (data/demo_7) agrees
to within 0.004. Arm poses are [x, y, z, qx, qy, qz, qw] in the robot root frame.
"""

from __future__ import annotations

import numpy as np

from policy.adapter import to_action20, validate_action

HOME_LEFT = (0.3497, 0.2994, 0.9886, -0.0019, -0.9908, -0.1304, 0.0371)
HOME_RIGHT = (0.3494, -0.2983, 0.9900, -0.0037, -0.9897, 0.1373, 0.0396)
ZERO_WHEELS = (0.0, 0.0, 0.0, 0.0)


class StubPolicy:
    """Same interface as policy.act_baseline.ActBaseline: reset() and predict(obs)."""

    device = "cpu"

    def __init__(self):
        self._action = to_action20(HOME_LEFT, HOME_RIGHT, False, False, ZERO_WHEELS)
        validate_action(self._action)

    def reset(self) -> None:
        """Nothing to reset: the stub has no per-episode state."""

    def predict(self, obs: dict) -> np.ndarray:  # observation is ignored
        return self._action.copy()
