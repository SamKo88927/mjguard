"""Measure how far each physics preset settles from its plan, with the pick-and-place loop the README quotes.

uv run python scripts/measure_tracking.py [preset ...]        # default: every built-in preset

Simulation only (MuJoCo Menagerie models and their own servos, as configured by each preset). For each preset and
speed (0.3, 0.5, 1.0) it previews and executes a six-step sequence twice: above a target, straight down, straight up,
across to a second target (the first one turned 15 degrees about the base), straight down, rest. It prints the worst
settled tool-point error of any step (`executed.tool_tracking_error_mm`) against the preset's planning margin, which
is also the `PLAN_STALE` tolerance between sequence steps, and any refusal.

The targets are the ones the end-to-end preset tests use (tests/test_menagerie.py).
"""

from __future__ import annotations

import math
import sys
from typing import Any

from mjguard.config import load, presets
from mjguard.executor import Executor, SimTransport

TARGETS: dict[str, tuple[float, float, float]] = {
    "fr3": (430, 110, 312),
    "gen3": (354, 91, 217),
    "iiwa14": (518, 132, 142),
    "low_cost_robot_arm": (-115, -30, 84),
    "panda": (450, 100, 250),
    "piper": (287, 74, 191),
    "so_arm100": (47, -185, 150),
    "so_arm101": (90, -287, 130),
    "ur10e": (-272, 501, 347),
    "ur5e": (400, 150, 300),
    "xarm7": (310, 79, 174),
    "yam": (188, 48, 201),
    "z1": (69, 18, 146),
}
SPEEDS = (0.3, 0.5, 1.0)
LIFT_MM = 40.0
TURN_DEG = 15.0


def steps_for(target: tuple[float, float, float], tool_down: bool) -> list[dict[str, Any]]:
    x, y, z = target
    a = math.radians(TURN_DEG)
    x2, y2 = x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)

    def move(px: float, py: float, pz: float, path: str = "joint") -> dict[str, Any]:
        return {"tool": "move_to", "x_mm": px, "y_mm": py, "z_mm": pz, "tool_down": tool_down, "path": path}

    return [
        move(x, y, z + LIFT_MM),
        move(x, y, z, "line"),
        move(x, y, z + LIFT_MM, "line"),
        move(x2, y2, z + LIFT_MM),
        move(x2, y2, z, "line"),
        {"tool": "rest"},
    ]


def measure(preset: str, speed: float) -> str:
    config = load(preset)
    executor = Executor(config, SimTransport(config))
    plan: dict[str, Any] | None = None
    for tool_down in (True, False):  # as the preset tests do: tool pointing down if the arm can, else any direction
        steps = steps_for(TARGETS[preset], tool_down)
        preview = executor.preview_sequence(steps, speed=speed)
        if preview["ok"]:
            plan = preview
            break
    if plan is None:
        return f"{preset:20s} speed {speed}: sequence refused at preview ({preview['refusal']['code']})"
    worst, notes = 0.0, []
    for run in range(2):
        if run:
            plan = executor.preview_sequence(steps, speed=speed)
            if not plan["ok"]:
                notes.append(f"run 2 preview {plan['refusal']['code']}")
                break
        r = executor.execute(plan["plan_id"])
        for step in r.get("steps", []):
            worst = max(worst, float(step["executed"]["tool_tracking_error_mm"]))
        if not r["ok"]:
            details = r["refusal"].get("details", {})
            notes.append(f"{r['refusal']['code']} at step {details.get('step')} {details.get('off_mm', '')}".strip())
    margin = config.limits.planning_margin_mm
    kind = "physics" if config.actuators else "kinematic"
    return f"{preset:20s} speed {speed}: worst {worst:5.1f} / {margin:g} mm ({kind}) {'; '.join(notes)}".rstrip()


def main(argv: list[str]) -> int:
    names = argv or sorted(presets())
    for preset in names:
        for speed in SPEEDS:
            print(measure(preset, speed), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
