"""RoArm-M3 preset, wrist attachments and the real-arm serial transport (against the protocol stand-in)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mjguard import cli
from mjguard.config import ConfigError, load
from mjguard.executor import Executor, SimTransport
from mjguard.guard import Guard, Refusal
from mjguard.roarm import (
    STOCK_GRIPPER,
    FakeFirmware,
    GripperMap,
    RoArmTransport,
    TransportError,
    parse_feedback,
)

PRESET = Path(__file__).parents[1] / "src" / "mjguard" / "presets" / "roarm_m3.toml"
# A camera pod on the wrist, like the author's arm: it hangs below the claw when the tool points down.
CAMERA = """
[[attachments]]
name = "camera"
body = "link5"
size_mm = [70, 60, 50]
center_mm = [0, -50, 60]
"""


def with_camera(tmp_path: Path) -> Path:
    text = PRESET.read_text().replace('mjcf = "models/roarm_m3.xml"', f'mjcf = "{PRESET.parent}/models/roarm_m3.xml"')
    path = tmp_path / "roarm_cam.toml"
    path.write_text(text + CAMERA)
    return path


def arm(lag: float = 1.0, hand: float = STOCK_GRIPPER.raw_open) -> tuple[Executor, FakeFirmware, RoArmTransport]:
    config = load("roarm_m3")
    home = Guard(config).model.home
    fw = FakeFirmware([*home, hand], lag=lag)
    transport = RoArmTransport(fw, STOCK_GRIPPER)
    return Executor(config, transport), fw, transport


def test_preset_is_bundled_and_rest_pose_passes() -> None:
    config = load("roarm_m3")
    assert config.mjcf.exists() and config.mjcf.parent.name == "models"
    guard = Guard(config)
    refusal, clearance = guard.check_configuration(guard.model.home, guard.model.home_gripper)
    assert refusal is None and clearance > 100


def test_attachment_is_checked_against_the_table(tmp_path: Path) -> None:
    plain = Guard(load("roarm_m3"))
    cam = Guard(load(with_camera(tmp_path)))
    assert len(cam.model.moving_geoms) == len(plain.model.moving_geoms) + 1
    # Reach forward and low: the bare claw passes, the pod hanging off the wrist comes too close to the table.
    q = np.radians([0.0, 30.0, 130.0, 50.0, 0.0])
    bare_refusal, bare = plain.check_configuration(q)
    pod_refusal, with_pod = cam.check_configuration(q)
    assert bare_refusal is None
    assert pod_refusal is not None and pod_refusal.code == "TABLE_CLEARANCE"
    assert with_pod < bare - 10


def test_attachment_on_unknown_body_is_a_config_error(tmp_path: Path) -> None:
    path = with_camera(tmp_path)
    path.write_text(path.read_text().replace('body = "link5"', 'body = "nope"'))
    with pytest.raises(ConfigError, match="no body 'nope'"):
        Guard(load(path))


@pytest.mark.parametrize(
    "bad",
    ["size_mm = [70, 0, 50]", "center_mm = [0, 1]"],
)
def test_attachment_values_are_validated(tmp_path: Path, bad: str) -> None:
    path = with_camera(tmp_path)
    key = bad.split(" =")[0]
    lines = [bad if line.startswith(key) else line for line in path.read_text().splitlines()]
    path.write_text("\n".join(lines))
    with pytest.raises(ConfigError):
        load(path)


def test_real_transport_runs_a_checked_motion_and_reports_measured_joints() -> None:
    executor, fw, transport = arm()
    try:
        r = executor.move_joints({"base": 20, "elbow": 80}, speed=1.0)
        assert r["ok"] is True, r
        assert abs(r["state"]["joints"]["base"] - 20) < 2
        assert r["state"]["backend"] == "roarm-m3"
        moves = [c for c in fw.sent if c["T"] == 102]
        assert len(moves) >= r["plan"]["waypoints"]
        assert all(c["acc"] > 0 and 40 <= c["spd"] <= 2500 for c in moves)
        assert transport.last_loads["tS"] == 40
        assert r["executed"]["servo_loads"]["tS"] == 40
        assert set(r["executed"]["joint_error_deg"]) == set(load("roarm_m3").joints)
        assert all(abs(v) < 2 for v in r["executed"]["joint_error_deg"].values())
    finally:
        transport.close()


def test_refused_motion_sends_nothing() -> None:
    executor, fw, transport = arm()
    try:
        before = len([c for c in fw.sent if c["T"] == 102])
        r = executor.move_joints({"shoulder": 120})
        assert r["ok"] is False
        assert len([c for c in fw.sent if c["T"] == 102]) == before
    finally:
        transport.close()


def test_arm_that_cannot_keep_up_is_stopped_and_holds() -> None:
    executor, fw, transport = arm(lag=0.05)
    try:
        r = executor.move_joints({"base": 90}, speed=1.0)
        assert r["ok"] is False and r["refusal"]["code"] == "STOPPED"
        last = fw.sent[-1] if fw.sent[-1]["T"] == 102 else [c for c in fw.sent if c["T"] == 102][-1]
        assert abs(last["base"] - float(fw.q[0])) < 0.1  # told to hold where it is, not to snap to the target
    finally:
        transport.close()


def test_claw_closes_in_steps_and_stops_at_contact() -> None:
    executor, fw, transport = arm()
    try:
        fw.hand_stop = 2.4  # an object between the jaws (stock claw: 1.57 open, 3.13 closed)
        executor.gripper(0.0)
        assert transport.gripper_contact is True
        hand = [c["hand"] for c in fw.sent if c["T"] == 102]
        assert max(hand) < 2.5  # never squeezed toward fully closed once it touched
    finally:
        transport.close()


def test_silent_arm_is_reopened_once_then_reported() -> None:
    _, fw, transport = arm()
    try:
        transport.feedback_timeout_s = 0.2
        fw.silent, fw.recovers_on_reopen = True, True
        transport.read()
        assert fw.reopened == 1
        fw.silent, fw.recovers_on_reopen = True, False
        with pytest.raises(TransportError):
            transport.read()
    finally:
        transport.close()


def test_limp_arm_is_detected_and_hold_engages_without_moving() -> None:
    _, fw, transport = arm()
    try:
        fw.limp = True
        assert transport.torque_off() is True
        q0 = fw.q.copy()
        transport.hold()
        assert transport.torque_off() is False
        assert np.allclose(fw.q[:5], q0[:5], atol=1e-3)
    finally:
        transport.close()


@pytest.mark.parametrize(
    "line",
    [
        b"boot log",
        b"{not json",
        b'{"T": 1051, "b": 1}',
        b'{"T": 7}',
        b'{"T":1051,"b":NaN,"s":0,"e":0,"t":0,"r":0,"g":0}',
    ],
)
def test_parse_feedback_ignores_anything_but_a_full_frame(line: bytes) -> None:
    assert parse_feedback(line) is None


def test_gripper_map_round_trip_and_clamp(tmp_path: Path) -> None:
    claw = GripperMap(raw_closed=1.18, raw_open=2.58, name="gc3")
    assert claw.to_raw(0) == pytest.approx(1.18) and claw.to_raw(1.2) == pytest.approx(2.58)
    assert claw.to_raw(5) == pytest.approx(2.58) and claw.from_raw(0.0) == 0.0
    path = tmp_path / "claw.json"
    path.write_text(json.dumps({"raw_closed": 1.18, "raw_open": 2.58}))
    assert GripperMap.load(path).name == "claw"
    with pytest.raises(ValueError):
        GripperMap(1.0, 1.1)


def test_cli_fake_arm_reports_pose_and_needs_a_claw(capsys: pytest.CaptureFixture[str]) -> None:
    config = load("roarm_m3")
    with pytest.raises(ValueError, match="gripper-map"):
        cli._roarm_transport(config, "fake", None)  # pyright: ignore[reportPrivateUsage]
    transport = cli._roarm_transport(config, "fake", "stock")  # pyright: ignore[reportPrivateUsage]
    try:
        err = capsys.readouterr().err
        assert "measured base 0.0" in err and "inside the envelope" in err
    finally:
        transport.close()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="roarm_m3"):
        cli._roarm_transport(load("ur5e"), "fake", "stock")  # pyright: ignore[reportPrivateUsage]


def test_too_low_target_suggests_the_lowest_height_that_plans(tmp_path: Path) -> None:
    """The straight line from rest toward a low target is unreachable with the tool down, so the useful suggestion
    is right above the target. With a pod hanging below the wrist the tool's own limit is not enough: search up."""
    for path in (PRESET, with_camera(tmp_path)):
        config = load(path)
        executor = Executor(config, SimTransport(config))
        r = executor.move_to(250, 60, 10)
        s = r["refusal"]["suggestion"]
        assert s["kind"] == "raised" and (s["x_mm"], s["y_mm"]) == (250.0, 60.0)
        low = math.ceil(config.limits.planning_clearance_mm + 1)
        assert s["z_mm"] >= low
        if s["z_mm"] > low:  # searched upward: 1 mm lower must not plan, or it was not the lowest
            q, g = executor.transport.read()
            lower = np.array([0.25, 0.06, (s["z_mm"] - 1) / 1000])
            assert isinstance(executor.guard.plan_pose(q, lower, np.array([0.0, 0.0, -1.0]), g), Refusal)
        assert executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"])["ok"] is True


def test_state_says_moving_only_while_the_arm_runs() -> None:
    executor, _, transport = arm()
    seen: list[bool] = []
    try:
        executor.events.subscribe(lambda e: seen.append(e["state"]["moving"]) if e["type"] == "progress" else None)
        r = executor.move_joints({"base": 15}, speed=1.0)
        assert r["state"]["moving"] is False
        assert executor.move_joints({"shoulder": 120})["state"]["moving"] is False
        executor.events.flush()
        assert seen[0] is True  # the last progress event comes from the settled arm, after the motion
    finally:
        transport.close()


def test_claw_opens_fully_alone_and_with_an_arm_move() -> None:
    executor, fw, transport = arm(hand=STOCK_GRIPPER.raw_closed)
    try:
        r = executor.gripper(1.0)
        assert r["ok"] is True and abs(float(fw.q[5]) - STOCK_GRIPPER.raw_open) < 0.05, (r, fw.q)
        executor.gripper(0.5)  # closing: the stepped close, stops at the goal
        assert abs(float(fw.q[5]) - STOCK_GRIPPER.to_raw(0.6)) < 0.05
        r = executor.move_joints({"base": 20}, speed=1.0)
        assert r["ok"] is True
    finally:
        transport.close()


def test_arm_moved_by_hand_outside_its_range_can_move_back_in() -> None:
    """Measured on the author's arm: torque off, base turned by hand, shoulder at -92.4 deg (range +-90, plans
    +-88). Every motion used to be refused, including the ones back into range."""
    config = load("roarm_m3")
    limp = np.radians([95.9, -92.4, 161.4, 14.2, 3.3])
    fw = FakeFirmware([*limp, STOCK_GRIPPER.raw_open])
    fw.limp = True
    transport = RoArmTransport(fw, STOCK_GRIPPER)
    executor = Executor(config, transport)
    try:
        assert transport.torque_off() is True
        assert executor.move_joints({"shoulder": -95})["refusal"]["code"] == "JOINT_LIMIT"  # the goal must be in range
        r = executor.move_joints({"base": 14.3, "shoulder": -43.7, "elbow": 122.2, "wrist_pitch": -36.7}, speed=1.0)
        assert r["ok"] is True, r
        shoulder = [c["shoulder"] for c in fw.sent if c["T"] == 102]
        assert min(shoulder) >= limp[1] - 1e-6  # never farther out than it started
        assert transport.torque_off() is False
    finally:
        transport.close()
