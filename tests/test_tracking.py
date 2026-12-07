"""The README's tracking numbers: with simulated gravity compensation the UR5e and Panda settle on their plan.

Measured: within 0.2 mm (Panda) and 0.6 mm (UR5e) over 30 random reachable targets. The bound here is looser so the
test does not depend on the platform's floating point. Before 0.5.0 both settled about 6 mm below the plan.
"""

from __future__ import annotations

import pytest

from mjguard.config import load
from mjguard.executor import Executor, SimTransport

pytestmark = pytest.mark.menagerie

TARGETS = {
    "panda": [(450, 100, 250), (400, -50, 120), (520, 150, 300)],
    "ur5e": [(400, 150, 300), (350, 0, 120), (450, 220, 200)],
}


@pytest.mark.parametrize("preset", sorted(TARGETS))
def test_industrial_presets_settle_on_their_plan(preset: str) -> None:
    config = load(preset)
    assert config.gravity_compensation
    executor = Executor(config, SimTransport(config))
    for x, y, z in TARGETS[preset]:
        r = executor.move_to(x, y, z)
        assert r["ok"] is True, r["refusal"]
        assert r["executed"]["tool_tracking_error_mm"] < 2.0
        assert abs(r["state"]["tool"]["z_mm"] - z) < 2.0
