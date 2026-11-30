"""Every built-in preset, on the real robot model from MuJoCo Menagerie, simulated with its own position servos.

Each preset must: pass its rest pose, reach a target near its own rest pose, refuse a target in the table and one out
of reach, keep the measured arm above the hard clearance limit, and accept the suggestion it returns.
"""

from __future__ import annotations

import math

import pytest

from mjguard.config import load, presets
from mjguard.executor import Executor, SimTransport

pytestmark = pytest.mark.menagerie

# A reachable target for each robot: below and to the side of its rest pose, along the direction the arm faces.
TARGETS: dict[str, tuple[float, float, float]] = {
    "fr3": (430, 110, 312),
    "gen3": (354, 91, 217),
    "iiwa14": (518, 132, 142),
    "low_cost_robot_arm": (-115, -30, 84),
    "panda": (450, 100, 250),
    "piper": (287, 74, 191),
    "roarm_m3": (250, 60, 80),
    "so_arm100": (47, -185, 150),
    "so_arm101": (90, -287, 130),
    "ur10e": (-272, 501, 347),
    "ur5e": (400, 150, 300),
    "xarm7": (310, 79, 174),
    "yam": (188, 48, 201),
    "z1": (69, 18, 146),
}


def test_every_preset_has_a_target() -> None:
    assert set(TARGETS) == set(presets())


@pytest.mark.parametrize("preset", sorted(TARGETS))
def test_preset(preset: str) -> None:
    config = load(preset)
    executor = Executor(config, SimTransport(config))
    hard = config.limits.min_clearance_mm
    guard = executor.guard
    assert guard.check_configuration(guard.model.home, guard.model.home_gripper)[0] is None
    if config.gripper is not None:  # at the rest pose, well clear of the table
        for opening in (1.0, 0.0, 0.5):
            g = executor.gripper(opening)
            assert g["ok"] is True, g["refusal"]
            assert abs(g["state"]["gripper_opening"] - opening) < 0.05

    target = TARGETS[preset]
    r = executor.move_to(*target)
    if not r["ok"]:
        r = executor.move_to(*target, tool_down=False)
    assert r["ok"] is True, r["refusal"]
    tool = r["state"]["tool"]
    assert math.dist((tool["x_mm"], tool["y_mm"], tool["z_mm"]), target) < 50  # physics: servos lag and sag
    assert r["executed"]["min_clearance_mm"] >= hard

    assert executor.move_to(target[0], target[1], 0)["refusal"]["code"] == "TABLE_CLEARANCE"
    far = executor.move_to(5000, 0, 200)
    assert far["refusal"]["code"] == "UNREACHABLE"
    s = far["refusal"].get("suggestion")
    if s is not None:
        follow = executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"], tool_down=s["tool_down"])
        assert follow["ok"] is True, follow["refusal"]
        assert follow["executed"]["min_clearance_mm"] >= hard
    line = executor.move_to(target[0], target[1], target[2] + 40, tool_down=r["state"]["tool"]["axis"][2] < -0.99)
    if line["ok"]:
        down = executor.move_to(
            target[0], target[1], target[2], tool_down=line["state"]["tool"]["axis"][2] < -0.99, path="line"
        )
        # A straight line is a stricter path than any-path; some arms (the Z1 folds its wrist into its upper arm)
        # cannot take it here, and must say why in geometric terms. Since 0.6.0 self-collision has a planning
        # margin too, so a line that would brush the arm's own links is refused before it runs (no ENVELOPE_BREACH).
        assert down["ok"] is True or down["refusal"]["code"] in {
            "COLLISION",
            "TABLE_CLEARANCE",
            "SELF_CLEARANCE",
            "UNREACHABLE",
        }
    assert executor.rest()["ok"] is True


def test_grippers_configured() -> None:
    with_gripper = {p for p in presets() if load(p).gripper is not None}
    assert with_gripper == {"panda", "so_arm100", "so_arm101", "low_cost_robot_arm", "piper", "yam", "roarm_m3"}


@pytest.mark.parametrize(("preset", "xy"), [("ur5e", (400, 150)), ("panda", (450, 100))])
def test_servo_sag_stays_above_the_hard_limit(preset: str, xy: tuple[float, float]) -> None:
    """Under physics the arm settles a few mm below the plan; the planning margin must absorb that."""
    config = load(preset)
    executor = Executor(config, SimTransport(config))
    s = executor.move_to(*xy, 0)["refusal"]["suggestion"]
    r = executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"], tool_down=s["tool_down"])
    assert r["ok"] is True, r
    assert r["executed"]["min_clearance_mm"] >= config.limits.min_clearance_mm
    assert r["state"]["min_clearance_mm"] >= config.limits.min_clearance_mm


def test_check_lists_contacts_allowed_from_the_rest_pose(capsys: pytest.CaptureFixture[str]) -> None:
    """Gen3's base and shoulder hulls overlap by design; check must show that, not hide it."""
    import json

    from mjguard.cli import main

    assert main(["check", "gen3"]) == 0
    report = json.loads(capsys.readouterr().out)
    pairs = [c["bodies"] for c in report["contacts_allowed_from_rest_pose"]]
    assert ["base_link", "shoulder_link"] in pairs


def test_check_lists_self_gaps_inside_the_margin_at_rest(capsys: pytest.CaptureFixture[str]) -> None:
    """The low-cost arm's upper arm sits 0.9 mm from its base at rest: allowed, but listed."""
    import json

    from mjguard.cli import main

    assert main(["check", "low_cost_robot_arm"]) == 0
    report = json.loads(capsys.readouterr().out)
    gaps = {tuple(c["bodies"]): c["gap_mm_at_rest"] for c in report["self_gaps_allowed_from_rest_pose"]}
    assert 0 < gaps[("base_link", "shoulder_to_elbow")] < 2


@pytest.mark.parametrize("joints_deg", [(68, -66, 74, 73, 53), (-8, -74, 59, 92, -1), (72, -71, 72, 74, -38)])
def test_self_margin_keeps_a_sagging_hobby_arm_off_itself(joints_deg: tuple[float, ...]) -> None:
    """Found by a random search on SO-ARM101 under physics with the margin off: each fast fold passed planning 0.6 to
    2 mm from self-contact, then the gripper sagged into the shoulder and the monitor halted the arm. With the
    preset's self margin it is refused before anything moves."""
    from dataclasses import replace

    config = load("so_arm101")
    target = dict(zip(config.joints, joints_deg, strict=True))
    off = replace(config, limits=replace(config.limits, self_clearance_mm=0))
    r = Executor(off, SimTransport(off)).move_joints(target, speed=1.0)
    assert r["ok"] is False and r["refusal"]["code"] == "ENVELOPE_BREACH" and "contact" in r["refusal"]["message"]
    r = Executor(config, SimTransport(config)).move_joints(target, speed=1.0)
    assert r["ok"] is False and r["refusal"]["code"] == "SELF_CLEARANCE"


@pytest.mark.parametrize(
    ("preset", "box", "approach_z", "tool_down"),
    [
        ("iiwa14", (518, -100, 80), 20, True),
        ("panda", (450, -200, 80), 60, True),
        ("z1", (250, -60, 50), 105, False),
        ("so_arm101", (200, -200, 30), 65, False),
    ],
)
def test_measured_arm_keeps_the_obstacle_gap_under_physics(
    preset: str, box: tuple[float, float, float], approach_z: float, tool_down: bool
) -> None:
    """Plans keep gap + margin; under the model's own servos the measured arm must stay above the hard gap, cycle
    after cycle. Before 0.3.2 the iiwa touched the box and the Z1 settled 2.7 mm from it with ok=true."""
    import tomllib
    from pathlib import Path

    from mjguard.config import from_dict

    path = Path(__file__).parents[1] / f"src/mjguard/presets/{preset}.toml"
    data = tomllib.loads(path.read_text())
    data["obstacles"] = [{"name": "box", "shape": "box", "size_mm": [120, 120, box[2] * 2], "center_mm": list(box)}]
    config = from_dict(data, path.parent)
    executor = Executor(config, SimTransport(config))
    hard = config.limits.obstacle_clearance_mm
    s = executor.move_to(box[0], box[1], approach_z, tool_down=tool_down)["refusal"]["suggestion"]
    for _ in range(3):
        r = executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"], tool_down=s["tool_down"])
        assert r["ok"] is True, r.get("refusal")
        assert r["executed"]["min_obstacle_gap_mm"] >= hard
        assert executor.guard.model.obstacle_clearance(*executor.transport.read())[0] >= hard
        assert executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"] + 120, tool_down=s["tool_down"])["ok"] is True


def test_a_motion_that_does_not_arrive_reports_target_missed() -> None:
    """From where this sequence leaves it, Kinova Gen3 runs the checked path to (450, 100, 200) and settles ~19 mm away.
    Before 0.5.0 that came back ok=true."""
    config = load("gen3")
    executor = Executor(config, SimTransport(config))
    for target in ((354, 91, 217), (400, 0, 300), (300, -150, 250)):  # these arrive within ~1 mm
        assert executor.move_to(*target)["ok"] is True
    r = executor.move_to(450, 100, 200)
    assert r["ok"] is False and r["refusal"]["code"] == "TARGET_MISSED"
    assert r["refusal"]["details"]["miss_mm"] > config.limits.arrival_tolerance
    assert "message_human" in r["refusal"]


def test_gravity_compensation_makes_industrial_presets_arrive() -> None:
    from dataclasses import replace

    config = load("gen3")
    on = Executor(config, SimTransport(config)).move_to(300, -150, 250)
    off_config = replace(config, gravity_compensation=False)
    off = Executor(off_config, SimTransport(off_config)).move_to(300, -150, 250)
    assert on["ok"] is True and on["executed"]["tool_tracking_error_mm"] < 3
    assert off["executed"]["tool_tracking_error_mm"] > on["executed"]["tool_tracking_error_mm"]
