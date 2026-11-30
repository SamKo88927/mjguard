"""Real-arm transport for the Waveshare RoArm-M3: its JSON protocol over USB serial.

The executor plans and checks every motion in MuJoCo, then hands the checked waypoints to a transport. This one
streams them to the arm's ESP32 firmware and reports the joints the arm measured, so the monitor checks what really
ran. It pairs with the built-in `roarm_m3` preset, whose joints map 1:1 to the firmware's.

Protocol (RoArm-M3 firmware, JSON lines at 115200 baud):
    {"T":102, "base":..., "shoulder":..., "elbow":..., "wrist":..., "roll":..., "hand":..., "spd":..., "acc":...}
        all joints, firmware radians; spd in servo steps/s, acc in 100 steps/s^2
    {"T":105}  request feedback; the arm answers {"T":1051, "b":..., "s":..., "e":..., "t":..., "r":..., "g":..., ...}
        tB..tG in the answer are servo loads; they are kept in `last_loads`.

Hardware notes, measured on one arm (ported from roarm-mcp, where they were found):
- Opening the port with DTR or RTS low resets the ESP32 on macOS and the arm re-runs its power-on motion. The port
  is opened with both lines asserted.
- Feedback answers at 11-17 Hz and arrives late, so it is requested every FEEDBACK_PERIOD_S without blocking the
  waypoint stream, and tracking is judged against the targets sent in the last PATH_WINDOW_S.
- The stock firmware has no torque limit, so the claw never closes in one move. It closes in GRIP_STEP_RAD steps and
  stops at the first step the jaws fall GRIP_CONTACT_LAG_RAD behind (contact), then backs off and holds.
- Servos with torque off read their real position but hold nothing (loads read exactly 0). `hold()` sends one
  command to the measured pose, which engages torque without moving the arm.
- The claw is not 1:1: each claw needs a GripperMap measured on that claw (raw firmware value closed and open).
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .executor import FollowResult
from .model import Vec

FEEDBACK_PERIOD_S = 0.12
MIN_PERIOD_S = 0.05  # at most 20 waypoints/s, the rate verified on the arm; faster plans run slower
PATH_WINDOW_S = 0.5
STEPS_PER_RAD = 4096 / (2 * math.pi)
ACC = 15  # x100 steps/s^2
SETTLE_S = 1.0
SETTLE_TOL_RAD = 0.03
GRIP_STEP_RAD = 0.03
GRIP_SPD = 250
GRIP_CONTACT_LAG_RAD = 0.05
GRIP_BACKOFF_RAD = 0.03
GRIP_STEP_WAIT_S = 0.15
GRIPPER_OPEN = 1.2  # the preset's gripper joint: 0 = closed, 1.2 = open
LOAD_KEYS = ("tB", "tS", "tE", "tT", "tR", "tG")


class TransportError(RuntimeError):
    """The arm did not answer, or answered with something unusable. No motion should continue."""


class Port(Protocol):
    def read(self, size: int = 1) -> bytes: ...

    def write(self, data: bytes) -> int | None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class GripperMap:
    """Linear map between the preset's gripper joint (0 closed, 1.2 open) and the firmware's claw radians.

    raw_closed / raw_open are what the firmware reads with the jaws closed / fully open; either may be larger.
    Commands are clamped to [min(raw), max(raw)], so no target can drive the claw past its stops.
    """

    raw_closed: float
    raw_open: float
    name: str = "custom"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.raw_closed) and math.isfinite(self.raw_open)):
            raise ValueError("gripper raw values must be finite")
        if abs(self.raw_open - self.raw_closed) < 0.2:
            raise ValueError("raw_open and raw_closed must differ by at least 0.2 rad")

    def to_raw(self, q: float) -> float:
        t = float(np.clip(q / GRIPPER_OPEN, 0.0, 1.0))
        return self.raw_closed + t * (self.raw_open - self.raw_closed)

    def from_raw(self, raw: float) -> float:
        t = (raw - self.raw_closed) / (self.raw_open - self.raw_closed)
        return float(np.clip(t, 0.0, 1.0)) * GRIPPER_OPEN

    @classmethod
    def load(cls, path: Path) -> GripperMap:
        data = json.loads(path.read_text())
        return cls(float(data["raw_closed"]), float(data["raw_open"]), str(data.get("name", path.stem)))


# The stock claw: about 1.57 rad open and 3.13 rad closed. Other claws differ, even in direction, so the CLI makes
# the user name the claw instead of defaulting to this.
STOCK_GRIPPER = GripperMap(raw_closed=3.13, raw_open=1.5708, name="stock")


class LockedPort:
    """A serial port plus an exclusive lock file, so a second program cannot drive the same arm."""

    def __init__(self, port: Any, lock: Any) -> None:
        self._port, self._lock = port, lock

    def read(self, size: int = 1) -> bytes:
        return self._port.read(size)

    def write(self, data: bytes) -> int | None:
        return self._port.write(data)

    def reopen(self) -> None:
        """Close and reopen with DTR/RTS still asserted (no ESP32 reset); the lock stays held."""
        with contextlib.suppress(Exception):
            self._port.close()
        time.sleep(0.3)
        self._port.dtr = True
        self._port.rts = True
        self._port.open()
        time.sleep(0.2)

    def close(self) -> None:
        try:
            self._port.close()
        finally:
            self._lock.close()


def open_serial(device: str, baudrate: int = 115200) -> Port:  # pragma: no cover - needs the arm
    """Open the arm's serial port without resetting the ESP32 (DTR and RTS asserted before open)."""
    import fcntl
    import shutil
    import subprocess

    try:
        import serial  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise TransportError("the RoArm transport needs pyserial: pip install 'mjguard[roarm]'") from exc
    # The same lock file roarm-mcp takes, so the two cannot drive one arm at once.
    lock = Path(f"/tmp/roarm-{Path(device).name}.lock").open("w")  # noqa: SIM115 - held until close()
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        raise TransportError(f"{device} is locked by another program driving this arm") from exc
    if shutil.which("lsof") and Path(device).exists():
        holders = subprocess.run(["lsof", device], capture_output=True, text=True, timeout=3).stdout.strip()
        if holders:
            lock.close()
            raise TransportError(f"{device} is already open in another program:\n{holders}")
    port: Any = serial.Serial()
    port.port, port.baudrate, port.timeout, port.exclusive = device, baudrate, 0.05, True
    port.dtr = True
    port.rts = True
    try:
        port.open()
    except Exception as exc:
        lock.close()
        raise TransportError(f"cannot open {device}: {exc}") from exc
    return LockedPort(port, lock)


class RoArmTransport:
    """mjguard Transport for the RoArm-M3: streams checked waypoints and reports measured joints."""

    def __init__(
        self,
        port: Port,
        gripper: GripperMap = STOCK_GRIPPER,
        feedback_timeout_s: float = 1.0,
        max_tracking_error_rad: float = 0.35,
    ) -> None:
        self.name = "roarm-m3"
        self.port = port
        self.gripper = gripper
        self.feedback_timeout_s = feedback_timeout_s
        self.max_tracking_error_rad = max_tracking_error_rad
        self.last_loads: dict[str, float] = {}
        self.gripper_contact = False
        """True when the last claw close stopped at contact (it holds lightly, backed off)."""
        self._write_lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_t = 0.0
        self._fresh = threading.Condition()
        self._closed = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, name="roarm-serial-reader", daemon=True)
        self._reader.start()

    # ------------------------------------------------------------------ wire
    def _read_loop(self) -> None:
        buf = b""
        while not self._closed.is_set():
            try:
                chunk = self.port.read(4096)
            except Exception:
                if self._closed.is_set():
                    return
                time.sleep(0.05)
                continue
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                frame = parse_feedback(line)
                if frame is not None:
                    with self._fresh:
                        self._latest, self._latest_t = frame, time.monotonic()
                        self._fresh.notify_all()
            if len(buf) > 65536:  # never a frame: drop boot noise
                buf = b""

    def _send(self, command: dict[str, Any]) -> None:
        with self._write_lock:
            self.port.write((json.dumps(command) + "\n").encode())

    def _feedback(self) -> dict[str, Any]:
        """One fresh frame. If the arm went silent, reopen the port once and ask again: after some moves the
        firmware stops answering on an open port until it is reopened, while the arm itself is fine."""
        try:
            return self._feedback_once()
        except TransportError:
            reopen = getattr(self.port, "reopen", None)
            if reopen is None:
                raise
            reopen()
            return self._feedback_once()

    def _feedback_once(self) -> dict[str, Any]:
        asked = time.monotonic()
        self._send({"T": 105})
        with self._fresh:
            ok = self._fresh.wait_for(lambda: self._latest_t >= asked, timeout=self.feedback_timeout_s)
            if not ok or self._latest is None:
                raise TransportError(f"no feedback from the arm within {self.feedback_timeout_s:.1f} s")
            return self._latest

    def _decode(self, frame: dict[str, Any]) -> tuple[Vec, Vec]:
        self.last_loads = {k: float(frame[k]) for k in LOAD_KEYS if isinstance(frame.get(k), int | float)}
        q = np.array([frame["b"], frame["s"], frame["e"], frame["t"], frame["r"]], dtype=np.float64)
        return q, np.array([self.gripper.from_raw(float(frame["g"]))])

    def _command(self, q: Vec, g: float, previous: Vec, previous_g: float, period_s: float) -> None:
        # Ask for the speed that arrives in about one period, so motion stays continuous between waypoints. The claw
        # counts too (in firmware radians): a claw-only move would otherwise crawl at the minimum speed.
        claw = abs(self.gripper.to_raw(g) - self.gripper.to_raw(previous_g))
        delta = max(float(np.max(np.abs(q - previous))), claw)
        spd = int(np.clip(delta * STEPS_PER_RAD / max(period_s, 1e-3) * 1.15, 40, 2500))
        self._send_pose(q, self.gripper.to_raw(g), spd)

    def _send_pose(self, q: Vec, hand_raw: float, spd: int) -> None:
        lo, hi = sorted((self.gripper.raw_closed, self.gripper.raw_open))
        b, s, e, w, r = (float(v) for v in q[:5])
        hand = float(np.clip(hand_raw, lo, hi))
        pose = {"base": b, "shoulder": s, "elbow": e, "wrist": w, "roll": r, "hand": hand}
        self._send({"T": 102, **pose, "spd": spd, "acc": ACC})

    # ------------------------------------------------------------------ Transport
    def read(self) -> tuple[Vec, Vec]:
        return self._decode(self._feedback())

    def torque_off(self) -> bool:
        """True when every arm servo reports exactly zero load: torque is probably off (limp, moved by hand)."""
        self.read()
        arm = [self.last_loads.get(k) for k in LOAD_KEYS[:5]]
        return all(v == 0 for v in arm if v is not None) and any(v is not None for v in arm)

    def hold(self) -> tuple[Vec, Vec]:
        """Command the measured pose, which engages torque on limp servos without moving the arm."""
        q, g = self.read()
        self._send_pose(q, self.gripper.to_raw(float(g[0])), 40)
        return q, g

    def follow(
        self,
        waypoints: Sequence[Vec],
        gripper: Vec | None,
        period_s: float,
        should_stop: Callable[[], bool],
        on_waypoint: Callable[[Vec, Vec], None],
    ) -> FollowResult:
        """Send one waypoint every period_s (at least MIN_PERIOD_S) and pass every measured pose on.

        Stops early when should_stop() turns true or the measured arm is more than max_tracking_error_rad from every
        target sent in the last PATH_WINDOW_S; the arm is then told to hold its measured pose. If the arm stops
        answering mid-motion this raises TransportError; the servos finish the last (checked) waypoint they got.
        """
        period_s = max(period_s, MIN_PERIOD_S)
        self.gripper_contact = False
        measured, measured_g = self.read()
        if not waypoints:
            return FollowResult(False, 0)
        first, last = np.asarray(waypoints[0]), np.asarray(waypoints[-1])
        if (
            gripper is not None
            and np.allclose(first, last, atol=1e-9)
            and np.allclose(first, measured, atol=0.03)
            and float(gripper[0]) < float(measured_g[0]) - 0.02
        ):
            return self._close_gripper(measured, float(gripper[0]), should_stop, on_waypoint)
        g_start = float(measured_g[0])
        g_goal = g_start if gripper is None else float(gripper[0])
        previous: Vec = measured
        previous_g = g_start
        recent: list[tuple[float, Vec]] = [(time.monotonic(), measured)]
        with self._fresh:
            seen = self._latest_t
        start = last_fresh = next_request = time.monotonic()
        done = 0
        stopped = lost = False
        worst = 0.0
        n = len(waypoints)
        for i, wp in enumerate(waypoints):
            if should_stop():
                stopped = True
                break
            target = np.asarray(wp, dtype=np.float64)
            g_target = g_start + (g_goal - g_start) * (i + 1) / n
            self._command(target, g_target, previous, previous_g, period_s)
            previous, previous_g = target, g_target
            done += 1
            now = time.monotonic()
            recent = [(t, q) for t, q in recent if now - t <= PATH_WINDOW_S] + [(now, target)]
            due = start + (i + 1) * period_s
            while (now := time.monotonic()) < due:
                if now >= next_request:
                    self._send({"T": 105})
                    next_request = now + FEEDBACK_PERIOD_S
                with self._fresh:
                    frame, frame_t = self._latest, self._latest_t
                if frame is not None and frame_t > seen:
                    seen, last_fresh = frame_t, now
                    measured, measured_g = self._decode(frame)
                    on_waypoint(measured, measured_g)
                    worst = max(worst, min(_error(measured, t) for _, t in recent))
                    if worst > self.max_tracking_error_rad or should_stop():
                        break
                elif now - last_fresh > self.feedback_timeout_s:
                    lost = True
                    break
                time.sleep(0.005)
            if lost:
                raise TransportError(
                    f"the arm stopped answering mid-motion after {done} waypoints; it is finishing the last checked"
                    " waypoint it was sent"
                )
            if worst > self.max_tracking_error_rad or should_stop():
                stopped = True
                break
        if stopped:
            measured, measured_g = self.hold()  # hold where it is, no snap-back
            on_waypoint(measured, measured_g)
            return FollowResult(True, done)
        deadline = time.monotonic() + SETTLE_S
        while True:
            measured, measured_g = self.read()
            on_waypoint(measured, measured_g)
            # The claw counts, so a claw move reports where the jaws ended up; jaws blocked by an object just run
            # out the settle time.
            claw = abs(self.gripper.to_raw(float(measured_g[0])) - self.gripper.to_raw(g_goal))
            settled = max(float(np.max(np.abs(measured - previous))), claw) < SETTLE_TOL_RAD
            if settled or time.monotonic() > deadline:
                break
            time.sleep(FEEDBACK_PERIOD_S)
        return FollowResult(False, done)

    def _close_gripper(
        self, start: Vec, goal_q: float, should_stop: Callable[[], bool], on_waypoint: Callable[[Vec, Vec], None]
    ) -> FollowResult:
        """Close the jaws step by step; stop at contact and hold lightly. The arm joints hold where they are."""
        g = self.gripper
        toward_open = 1.0 if g.raw_open > g.raw_closed else -1.0
        goal_raw = g.to_raw(goal_q)
        cmd_raw = g.to_raw(float(self.read()[1][0]))
        steps = 0
        while (cmd_raw - goal_raw) * toward_open > 1e-6:
            if should_stop():
                q, gq = self.hold()
                on_waypoint(q, gq)
                return FollowResult(True, steps)
            cmd_raw = (
                max(goal_raw, cmd_raw - GRIP_STEP_RAD) if toward_open > 0 else min(goal_raw, cmd_raw + GRIP_STEP_RAD)
            )
            self._send_pose(start, cmd_raw, GRIP_SPD)
            steps += 1
            time.sleep(GRIP_STEP_WAIT_S)
            q, gq = self.read()
            on_waypoint(q, gq)
            if (g.to_raw(float(gq[0])) - cmd_raw) * toward_open > GRIP_CONTACT_LAG_RAD:
                self.gripper_contact = True
                self._send_pose(start, g.to_raw(float(gq[0])) + toward_open * GRIP_BACKOFF_RAD, GRIP_SPD)
                time.sleep(GRIP_STEP_WAIT_S)
                on_waypoint(*self.read())
                break
        return FollowResult(False, steps)

    def close(self) -> None:
        self._closed.set()
        with contextlib.suppress(Exception):
            self.port.close()
        self._reader.join(timeout=1.0)


def _error(measured: Vec, target: Vec) -> float:
    return float(np.max(np.abs(measured[:5] - target[:5])))


def parse_feedback(line: bytes) -> dict[str, Any] | None:
    """A T:1051 feedback frame with finite joint values, or None for anything else (boot log, echoes, noise)."""
    text = line.decode(errors="replace").strip()
    if not text.startswith("{"):
        return None
    try:
        frame = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(frame, dict) or frame.get("T") != 1051:
        return None
    try:
        for key in ("b", "s", "e", "t", "r", "g"):
            if not math.isfinite(float(frame[key])):
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return frame  # pyright: ignore[reportUnknownVariableType]


class FakeFirmware:
    """A stand-in for the arm's serial port that speaks the same protocol. For tests and `--roarm fake`.

    Joints move toward the last T:102 target at the commanded servo speed; feedback arrives `latency_s` late.
    Every command is kept in `sent`. `lag` < 1 slows the joints; `silent` stops answering; `hand_stop` is a raw claw
    value an object blocks the jaws at; `limp` reports zero loads until the first T:102 (torque off).
    """

    def __init__(self, start: Sequence[float], lag: float = 1.0, latency_s: float = 0.06, log: Any = None) -> None:
        self.q = np.asarray(start, dtype=np.float64).copy()
        self.target = self.q.copy()
        self.speed = np.full(6, 1.0)
        self.lag = lag
        self.sent: list[dict[str, Any]] = []
        self.silent = False
        self.limp = False
        self.recovers_on_reopen = False
        self.reopened = 0
        self.hand_stop: float | None = None
        self._hand_side = 0.0
        self.latency_s = latency_s
        self.log = log
        self._pending: list[tuple[float, bytes]] = []
        self._out = b"boot log line\n"
        self._t = time.monotonic()
        self._lock = threading.Lock()

    def _advance(self) -> None:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        step = self.speed * dt * self.lag
        self.q += np.clip(self.target - self.q, -step, step)
        if self.hand_stop is not None:
            if self._hand_side == 0.0:
                self._hand_side = 1.0 if self.q[5] >= self.hand_stop else -1.0
            if (self.q[5] - self.hand_stop) * self._hand_side < 0:
                self.q[5] = self.hand_stop

    def write(self, data: bytes) -> int:
        with self._lock:
            self._advance()
            for line in data.decode().splitlines():
                cmd = json.loads(line)
                self.sent.append(cmd)
                if self.log is not None and cmd["T"] != 105:
                    print(f"fake arm got: {line}", file=self.log, flush=True)
                if cmd["T"] == 102:
                    keys = ("base", "shoulder", "elbow", "wrist", "roll", "hand")
                    self.target = np.array([float(cmd[k]) for k in keys])
                    self.speed = np.full(6, max(float(cmd["spd"]), 1.0) / STEPS_PER_RAD)
                    self.limp = False
                elif cmd["T"] == 105 and not self.silent:
                    b, s, e, t, r, g = (round(float(v), 4) for v in self.q)
                    load = 0 if self.limp else 40
                    frame = {"T": 1051, "b": b, "s": s, "e": e, "t": t, "r": r, "g": g}
                    frame |= dict.fromkeys(LOAD_KEYS, load)
                    self._pending.append((time.monotonic() + self.latency_s, (json.dumps(frame) + "\n").encode()))
        return len(data)

    def read(self, size: int = 1) -> bytes:
        with self._lock:
            self._advance()
            now = time.monotonic()
            self._out += b"".join(data for due, data in self._pending if due <= now)
            self._pending = [(due, data) for due, data in self._pending if due > now]
            out, self._out = self._out[:size], self._out[size:]
        if not out:
            time.sleep(0.002)
        return out

    def reopen(self) -> None:
        self.reopened += 1
        if self.recovers_on_reopen:
            self.silent = False

    def close(self) -> None:
        pass
