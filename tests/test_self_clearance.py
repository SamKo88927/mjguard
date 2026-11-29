"""Self-clearance: plans keep arm links a margin apart, so servo lag and sag do not bring them into contact."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mjguard.config import ConfigError, RobotConfig, from_dict
from mjguard.executor import Executor, SimTransport
from mjguard.guard import Guard
from mjguard.messages import humanize

HERE = Path(__file__).parent

# Found by a random search over the test arm: contact-free, but the finger is 4.0 mm from the turret.
NEAR = (-103, 70, 133, 67)


def three_link(physics: bool = False, **limits: Any) -> RobotConfig:
    data = tomllib.loads((HERE / "three_link.toml").read_text())
    data["limits"].update(limits)
    if physics:  # the model's own position servos, which lag on a fast move
        data["arm"]["actuators"] = ["a_yaw", "a_shoulder", "a_elbow", "a_wrist"]
    return from_dict(data, HERE)


def test_contact_free_but_inside_the_margin_is_refused() -> None:
    guard = Guard(three_link())
    g = guard.model.home_gripper
    q = np.radians(NEAR)
    assert guard.model.contacts(q, g) == []
    refusal = guard.check_configuration(q, g)[0]
    assert refusal is not None and refusal.code == "SELF_CLEARANCE"
    assert {refusal.details["a"], refusal.details["b"]} == {"turret", "finger"}
    assert refusal.details["gap_mm"] == pytest.approx(4.0, abs=0.2)
    assert refusal.details["limit_mm"] == 5.0
    assert "turret" in refusal.message and "finger" in refusal.message
    # With the margin off, 0.5.0 behaviour: only contacts count.
    off = Guard(three_link(self_clearance_mm=0))
    assert off.check_configuration(q, g)[0] is None
    assert off.model.self_gaps(q, g) == {}


def test_a_plan_into_the_margin_is_refused_with_its_waypoint() -> None:
    guard = Guard(three_link())
    plan = guard.check_path(guard.model.home, np.radians(NEAR), guard.model.home_gripper)
    assert not hasattr(plan, "waypoints") and getattr(plan, "code", None) == "SELF_CLEARANCE"
    assert "waypoint" in plan.details  # type: ignore[union-attr]


def test_an_arm_that_starts_inside_the_margin_may_move_away_but_not_closer() -> None:
    guard = Guard(three_link())
    g = guard.model.home_gripper
    start = np.radians(NEAR)
    limits = guard.thresholds(start, g)
    assert len(limits.self_limits) == 1, "the close pair is recorded with its start gap"
    away = start + np.radians([0, 0, 0, 3])  # wrist out: the finger leaves the turret
    closer = start + np.radians([0, 3, 0, 0])  # shoulder down: the finger closes in, still without contact
    assert guard.model.contacts(closer, g) == []
    assert guard.check_configuration(away, g, limits)[0] is None
    refusal = guard.check_configuration(closer, g, limits)[0]
    assert refusal is not None and refusal.code == "SELF_CLEARANCE"
    assert refusal.details["limit_mm"] < 4.0  # its own start gap, not the configured margin
    # Another pair still gets the full margin: wrist in brings the finger toward the base.
    other = guard.check_configuration(start + np.radians([0, 0, 0, -3]), g, limits)[0]
    assert other is not None and other.code == "SELF_CLEARANCE" and other.details["limit_mm"] == 5.0
    assert guard.check_configuration(start, g, limits)[0] is None  # staying put is allowed
    assert guard.check_configuration(start, g)[0] is not None  # without the start gaps it is still refused


def test_an_arm_halted_in_self_contact_can_back_out_through_the_margin() -> None:
    """0.5.0's recovery rule: an arm halted touching itself may move away. On the way out its links pass 0 to 5 mm
    apart, which must not be refused for being inside the margin."""
    guard = Guard(three_link())
    g = guard.model.home_gripper
    touching = np.radians(np.add(NEAR, [0, 5, 0, 0]))  # finger into turret, hand into base: shallow contacts
    assert guard.model.contacts(touching, g)
    limits = guard.thresholds(touching, g)
    out = np.radians(np.add(NEAR, [0, 2, 0, 0]))  # both pairs apart again, 1.4 and 4.1 mm
    gaps = sorted(gap for gap, _, _ in guard.model.self_gaps(out, g).values())
    assert gaps and all(0 < gap < 0.005 for gap in gaps)
    assert guard.check_configuration(out, g, limits)[0] is None
    deeper = np.radians(np.add(NEAR, [0, 6, 0, 0]))
    refusal = guard.check_configuration(deeper, g, limits)[0]
    assert refusal is not None and refusal.code == "COLLISION"


def test_moving_away_from_inside_the_margin_runs() -> None:
    config = three_link()
    transport = SimTransport(config)
    transport.d.qpos[transport.model.qadr] = np.radians(NEAR)  # parked inside the margin (sag, or an older config)
    ex = Executor(config, transport)
    assert ex.move_joints(dict(zip(config.joints, (-103, 73, 133, 67), strict=True)))["refusal"]["code"] == (
        "SELF_CLEARANCE"
    )
    r = ex.move_joints(dict(zip(config.joints, (-103, 70, 133, 80), strict=True)))
    assert r["ok"] is True, r.get("refusal")
    assert ex.rest()["ok"] is True


def test_pairs_closer_than_the_margin_at_rest_are_allowed_and_listed(capsys: pytest.CaptureFixture[str]) -> None:
    """With a 60 mm margin several links of the test arm are already inside it at rest. That must not make every
    plan fail: those pairs keep their rest gap (minus a tolerance), and `mjguard check` lists them."""
    import json

    from mjguard.cli import main

    config = three_link(self_clearance_mm=60)
    guard = Guard(config)
    assert guard.model.rest_self_gaps, "the wide margin puts some pairs inside it at rest"
    assert guard.check_configuration(guard.model.home, guard.model.home_gripper)[0] is None
    ex = Executor(config, SimTransport(config))
    assert ex.gripper(1.0)["ok"] is True
    assert ex.rest()["ok"] is True

    path = HERE / "three_link.toml"
    data = path.read_text().replace("[limits]\n", "[limits]\nself_clearance_mm = 60\n")
    wide = path.with_name("three_link_wide_tmp.toml")
    try:
        wide.write_text(data)
        assert main(["check", str(wide)]) == 0
    finally:
        wide.unlink()
    report = json.loads(capsys.readouterr().out)
    listed = report["self_gaps_allowed_from_rest_pose"]
    assert listed and all(0 <= item["gap_mm_at_rest"] < 60 for item in listed)
    assert report["limits"]["self_clearance_mm"] == 60


def test_physics_motion_that_brushed_its_own_links_is_now_refused_at_plan_time() -> None:
    """Without a self margin this fast fold passed planning 4 mm from contact, then the servos' lag carried the finger
    into the base and the monitor halted the arm (ENVELOPE_BREACH). Now it is refused before anything moves."""
    target = dict(zip(three_link().joints, NEAR, strict=True))
    old = three_link(physics=True, self_clearance_mm=0)
    r = Executor(old, SimTransport(old)).move_joints(target, speed=1.0)
    assert r["ok"] is False and r["refusal"]["code"] == "ENVELOPE_BREACH"
    assert "contact" in r["refusal"]["message"]

    new = three_link(physics=True)
    ex = Executor(new, SimTransport(new))
    q0 = ex.transport.read()[0]
    r = ex.move_joints(target, speed=1.0)
    assert r["ok"] is False and r["refusal"]["code"] == "SELF_CLEARANCE"
    assert "executed" not in r and np.allclose(ex.transport.read()[0], q0)


def test_limits_and_messages() -> None:
    with pytest.raises(ConfigError, match="self_clearance_mm"):
        three_link(self_clearance_mm=-1)
    with pytest.raises(ConfigError, match="self_clearance_mm"):
        three_link(self_clearance_mm=math.inf)
    assert Guard(three_link()).describe()["self_clearance_mm"] == 5.0
    details = {"a": "turret", "b": "finger", "gap_mm": 2.3, "limit_mm": 5.0}
    en = humanize({"code": "SELF_CLEARANCE", "details": details}, "en")
    assert en["message_human"] == "The arm would fold too close to itself (short by 3 mm). Not moving."
    zh = humanize({"code": "SELF_CLEARANCE", "details": details}, "zh-TW")
    assert zh["message_human"] == "手臂會太靠近自己的其他部位（還差 3 mm），已停止規劃"  # noqa: RUF001
