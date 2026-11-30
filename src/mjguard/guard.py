"""The guard: plans motions, checks every waypoint, and explains refusals in a way a model can act on."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from .config import RobotConfig
from .model import ArmModel, Vec, interpolate

CODES = {
    "JOINT_LIMIT": "a joint would leave its allowed range",
    "TABLE_CLEARANCE": "a moving part would come too close to the floor or table",
    "TABLE_COLLISION": "a moving part would touch the floor or table",
    "COLLISION": "the arm would touch itself, an obstacle or something else in the scene",
    "OBSTACLE_CLEARANCE": "a moving part would come too close to a configured obstacle",
    "SELF_CLEARANCE": "two parts of the arm would come too close to each other",
    "WORKSPACE": "the tool point would leave the configured workspace box",
    "UNREACHABLE": "no joint solution reaches the target within tolerance",
    "BAD_TARGET": "the request is malformed",
    "BUSY": "another motion is running",
    "STOPPED": "the motion was stopped before it finished",
    "ENVELOPE_BREACH": "the measured arm left the envelope during the motion and was halted",
    "INTERNAL_ERROR": "a fault inside the server; the arm is free for the next call",
    "PAUSED": "the motion was paused on request; do not resume or start another motion unless asked",
    "NOTHING_TO_RESUME": "there is no paused motion to resume",
    "PLAN_UNKNOWN": "no previewed plan has this id",
    "PLAN_EXPIRED": "the previewed plan is too old; preview it again",
    "PLAN_USED": "the previewed plan already ran; a plan runs at most once",
    "PLAN_STALE": "the arm is no longer where the previewed plan starts; preview it again",
    "POSE_UNKNOWN": "no saved pose has this name",
    "STOP_LATCHED": "a latched stop is in force; nothing moves until release_stop()",
    "TARGET_MISSED": "the arm ran the checked path but settled too far from its end (overloaded or weak servos)",
}

SOURCES: dict[str, str] = {
    **dict.fromkeys(
        (
            "JOINT_LIMIT",
            "TABLE_CLEARANCE",
            "TABLE_COLLISION",
            "COLLISION",
            "OBSTACLE_CLEARANCE",
            "SELF_CLEARANCE",
            "WORKSPACE",
            "UNREACHABLE",
        ),
        "guard",
    ),
    **dict.fromkeys(("ENVELOPE_BREACH", "TARGET_MISSED"), "monitor"),
    **dict.fromkeys(
        (
            "BUSY",
            "STOPPED",
            "PAUSED",
            "STOP_LATCHED",
            "NOTHING_TO_RESUME",
            "PLAN_UNKNOWN",
            "PLAN_EXPIRED",
            "PLAN_USED",
            "PLAN_STALE",
        ),
        "state",
    ),
    **dict.fromkeys(("BAD_TARGET", "POSE_UNKNOWN"), "input"),
    "INTERNAL_ERROR": "internal",
}
"""Which layer each refusal code comes from. guard: the plan was refused in the model, nothing moved. monitor: the
arm moved and what it measurably did broke a hard limit or missed the target. state: the request was fine, the
system was not in a state to run it. input: the request was malformed. internal: a fault in the server."""


RAISE_SEARCH_MM = 150.0
RAISE_STEP_MM = 10.0
"""A target below the floor limit gets a suggestion right above it, searched up to this far above the limit."""


@dataclass
class Refusal:
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict[str, Any])
    suggestion: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "message": self.message, "details": self.details}
        if self.suggestion is not None:
            out["suggestion"] = self.suggestion
        return out


@dataclass(frozen=True)
class Plan:
    waypoints: list[Vec]
    min_clearance_mm: float
    min_obstacle_gap_mm: float = math.inf


LINE_STEP_M = 0.005
RELAX_TOLERANCE_MM = 0.5


def _mm(v: float) -> float:
    return round(v * 1000.0, 1)


class Thresholds(NamedTuple):
    """What a plan must respect, given where it starts."""

    floor_mm: float
    obstacle_mm: float
    tolerated: dict[frozenset[int], float]
    """Contacts the arm starts in: pair -> depth (m) it may keep."""
    self_limits: dict[frozenset[int], float]
    """Arm pairs that start inside the self-clearance margin: pair -> gap (m) they may not go below."""
    joint_bounds: tuple[Vec, Vec] | None = None
    """Joint range a waypoint may use: the planning range, widened to where a joint starts outside it."""


class Guard:
    def __init__(self, config: RobotConfig, model: ArmModel | None = None) -> None:
        self.config = config
        self.limits = config.limits
        self.model = model or ArmModel(config)
        margin = np.where(
            self.model.hinge, math.radians(self.limits.joint_margin_deg), self.limits.joint_margin_deg / 1000
        )
        self.lower = self.model.lower + margin
        self.upper = self.model.upper - margin
        step = math.radians(self.limits.max_step_deg)
        self.max_step = np.where(self.model.hinge, step, step * 0.05)  # slide joints: 3 deg ~ 2.6 mm at default

    # ------------------------------------------------------------------ single configurations
    def check_joints(self, q: Vec, bounds: tuple[Vec, Vec] | None = None) -> Refusal | None:
        if len(q) != self.model.n or not np.all(np.isfinite(q)):
            return Refusal("BAD_TARGET", f"give {self.model.n} finite joint values")
        lower, upper = bounds if bounds is not None else (self.lower, self.upper)
        for i, name in enumerate(self.config.joints):
            if not (lower[i] - 1e-9 <= q[i] <= upper[i] + 1e-9):
                unit = "deg" if self.model.hinge[i] else "mm"
                factor = 180 / math.pi if self.model.hinge[i] else 1000.0

                def scale(v: float, factor: float = factor) -> float:
                    return v * factor

                return Refusal(
                    "JOINT_LIMIT",
                    f"{name} would be {scale(float(q[i])):.1f} {unit}; allowed "
                    f"{scale(float(lower[i])):.1f} to {scale(float(upper[i])):.1f} {unit}",
                    {"joint": name},
                )
        return None

    def thresholds(self, start: Vec, gripper: Vec | None = None) -> Thresholds:
        """Clearance a plan must keep from the floor and from obstacles, given where the arm starts.

        Normally the planning values. If the measured arm already sits inside the planning margin (servo sag or
        tracking error after a move that was planned right at the margin), a plan may not get any closer than where
        it starts, but it may move: otherwise every motion, including moving away, would be refused and the arm
        would be stuck. Below the hard limit (an arm the monitor halted) the same holds: it may only move away.
        Contacts the arm starts in (it was halted touching itself or the floor) may not get deeper, and no new
        contact may appear; contacts with a configured obstacle are never tolerated. Two arm links that start closer
        than their self-clearance limit may not get closer than they start (each pair on its own). The monitor
        enforces the hard limits on the measured arm. A joint that starts outside its planning range (moved by
        hand with torque off, or sagged past the joint margin) may move back toward it but not farther out; the
        goal itself must be inside the range.
        """
        floor = self.limits.planning_clearance_mm
        start_clearance = self.model.clearance_mm(start, gripper)
        if start_clearance < floor:
            floor = start_clearance - RELAX_TOLERANCE_MM
        obstacle = self.limits.planning_obstacle_mm
        start_gap = self.model.obstacle_clearance(start, gripper)[0]
        if start_gap < obstacle:
            obstacle = start_gap - RELAX_TOLERANCE_MM
        self_limits: dict[frozenset[int], float] = {}
        for pair, (gap, _, _) in self.model.self_gaps(start, gripper).items():
            # A pair that starts touching (halted in contact) gets a limit too, or it could not back out through the
            # margin; how deep it may stay is the contact check's job.
            if gap < self.model.self_limit(pair):
                self_limits[pair] = max(gap, 0.0) - RELAX_TOLERANCE_MM / 1000
        start = np.asarray(start, float)
        bounds = (np.minimum(self.lower, start), np.maximum(self.upper, start))
        return Thresholds(floor, obstacle, self.model.contact_depths(start, gripper), self_limits, bounds)

    def check_configuration(
        self, q: Vec, gripper: Vec | None = None, thresholds: Thresholds | None = None
    ) -> tuple[Refusal | None, float]:
        refusal, clearance, _ = self._check(q, gripper, thresholds)
        return refusal, clearance

    def _check(
        self, q: Vec, gripper: Vec | None = None, thresholds: Thresholds | None = None
    ) -> tuple[Refusal | None, float, float]:
        """(refusal, floor clearance mm, obstacle gap mm) for one configuration."""
        floor_mm, obstacle_mm, tolerated, self_limits, bounds = thresholds or Thresholds(
            self.limits.planning_clearance_mm, self.limits.planning_obstacle_mm, {}, {}
        )
        refusal = self.check_joints(q, bounds)
        if refusal is not None:
            return refusal, math.nan, math.nan
        for c in self.model.contacts(q, gripper, tolerated):
            if c.floor:
                part = c.b if c.a == self.config.floor_geom else c.a
                return Refusal("TABLE_COLLISION", f"{part} would touch the floor", {"part": part}), 0.0, math.nan
            refusal = Refusal("COLLISION", f"{c.a} would touch {c.b} ({c.depth_mm} mm deep)", {"a": c.a, "b": c.b})
            return refusal, 0.0, math.nan
        clearance = self.model.clearance_mm(q, gripper)
        if clearance < floor_mm:
            return (
                Refusal(
                    "TABLE_CLEARANCE",
                    f"a moving part would be {clearance:.1f} mm above the floor; plans keep at least {floor_mm:.4g} mm",
                    {"clearance_mm": round(clearance, 1), "limit_mm": round(floor_mm, 1)},
                ),
                clearance,
                math.nan,
            )
        gap, part, obstacle = self.model.obstacle_clearance(q, gripper)
        if gap < obstacle_mm:
            return (
                Refusal(
                    "OBSTACLE_CLEARANCE",
                    f"{part} would be {max(gap, 0):.1f} mm from {obstacle}; plans keep at least {obstacle_mm:.4g} mm",
                    {
                        "part": part,
                        "obstacle": obstacle,
                        "gap_mm": round(max(gap, 0), 1),
                        "limit_mm": round(obstacle_mm, 1),
                    },
                ),
                clearance,
                gap,
            )
        near = self.model.self_clearance(q, gripper, self_limits)
        if near is not None:
            self_gap, a, b, limit = near
            return (
                Refusal(
                    "SELF_CLEARANCE",
                    f"{a} would be {self_gap:.1f} mm from {b}; plans keep arm parts at least {limit:.4g} mm apart",
                    {"a": a, "b": b, "gap_mm": round(self_gap, 1), "limit_mm": round(limit, 1)},
                ),
                clearance,
                gap,
            )
        pos, _ = self.model.tool(q)
        refusal = self.check_workspace(pos)
        return refusal, clearance, gap

    def check_workspace(self, pos: Vec) -> Refusal | None:
        for axis, (low, high) in self.limits.workspace_mm.items():
            v = float(pos["xyz".index(axis)]) * 1000
            if axis == "z":
                v -= self.model.floor_z * 1000  # z is the height above the floor everywhere on the surface
            if not low <= v <= high:
                return Refusal(
                    "WORKSPACE",
                    f"tool {axis} would be {v:.1f} mm; the workspace allows {low:g} to {high:g} mm",
                    {"axis": axis, "value_mm": round(v, 1)},
                )
        return None

    # ------------------------------------------------------------------ paths
    def check_waypoints(
        self,
        start: Vec,
        waypoints: list[Vec],
        start_gripper: Vec | None = None,
        gripper_goal: Vec | None = None,
    ) -> Plan | Refusal:
        """Check every waypoint of a path that starts at `start` (the measured arm), with the thresholds `start` allows.

        With `gripper_goal` the gripper moves along with the waypoints, the way a transport commands it: at waypoint i
        of n it is at `start_gripper + (gripper_goal - start_gripper) * (i + 1) / n`. This is the one place a path is
        checked: fresh plans, previewed plans before they run, and resumed remainders all come through here.
        """
        if not waypoints:
            return Refusal("BAD_TARGET", "the path has no waypoints")
        start = np.asarray(start, float)
        limits = self.thresholds(start, start_gripper)
        lowest = closest = math.inf
        n = len(waypoints)
        for i, q in enumerate(waypoints):
            g = start_gripper
            if gripper_goal is not None and start_gripper is not None:
                g = start_gripper + (gripper_goal - start_gripper) * ((i + 1) / n)
            refusal, clearance, gap = self._check(np.asarray(q, float), g, limits)
            if refusal is not None:
                refusal.details["waypoint"] = f"{i + 1}/{n}"
                return refusal
            lowest = min(lowest, clearance)
            closest = min(closest, gap)
        return Plan(list(waypoints), lowest, closest)

    def check_path(
        self, start: Vec, goal: Vec, gripper: Vec | None = None, gripper_goal: Vec | None = None
    ) -> Plan | Refusal:
        refusal = self.check_joints(goal)
        if refusal is not None:
            return refusal
        waypoints = interpolate(np.asarray(start, float), np.asarray(goal, float), float(np.min(self.max_step)))
        return self.check_waypoints(start, waypoints, gripper, gripper_goal)

    def solve(self, target: Vec, direction: Vec | None, current: Vec) -> Vec | Refusal:
        tol_mm = self.limits.position_tolerance_mm
        tol_deg = self.limits.angle_tolerance_deg
        seeds = [current, self.model.home]
        span = np.where(np.isfinite(self.upper - self.lower), self.upper - self.lower, 2 * math.pi)
        low = np.where(np.isfinite(self.lower), self.lower, -math.pi)
        rng = np.random.default_rng(0)  # same request, same answer: a suggestion must re-plan identically
        seeds += [low + rng.random(self.model.n) * span for _ in range(6)]
        best: tuple[float, Vec] | None = None
        closest = (math.inf, math.inf)
        for seed in seeds:
            q, pos_err, ang_err = self.model.solve_ik(target, direction, seed, self.lower, self.upper)
            if pos_err < closest[0]:
                closest = (pos_err, ang_err)
            if pos_err <= tol_mm and ang_err <= tol_deg:
                cost = float(np.max(np.abs(q - current)))
                if best is None or cost < best[0]:
                    best = (cost, q)
        if best is None:
            return Refusal(
                "UNREACHABLE",
                f"no joint solution reaches the target; the closest misses by {closest[0]:.1f} mm "
                f"and {closest[1]:.1f} deg",
                {"miss_mm": round(closest[0], 1), "miss_deg": round(closest[1], 1)},
            )
        return best[1]

    def plan_pose(
        self, current: Vec, target: Vec, direction: Vec | None, gripper: Vec | None = None, line: bool = False
    ) -> Plan | Refusal:
        if not np.all(np.isfinite(target)):
            return Refusal("BAD_TARGET", "target coordinates must be finite numbers")
        refusal = self.check_workspace(target)
        if refusal is not None:
            return refusal
        height = (float(target[2]) - self.model.floor_z) * 1000
        if height < self.limits.planning_clearance_mm:
            return Refusal(
                "TABLE_CLEARANCE",
                f"target z is {height:.1f} mm above the floor; the tool must stay at least "
                f"{self.limits.planning_clearance_mm:g} mm above it",
                {"z_mm": round(height, 1), "limit_mm": self.limits.planning_clearance_mm},
            )
        if line:
            return self.plan_line(current, target, direction, gripper)
        q = self.solve(target, direction, current)
        if isinstance(q, Refusal):
            return q
        return self.check_path(current, q, gripper)

    def plan_line(self, current: Vec, target: Vec, direction: Vec | None, gripper: Vec | None = None) -> Plan | Refusal:
        """The tool point follows the straight line to the target, sampled every LINE_STEP_M.

        The tool axis turns smoothly from where it points now to `direction` (or keeps pointing where it points now).
        IK is solved point by point from the previous solution, so the arm cannot flip configuration mid-line; a
        jump bigger than a few waypoint steps means the line crosses a singularity or leaves reach, and is refused.
        """
        start, axis0 = self.model.tool(current)
        axis1 = axis0 if direction is None else direction
        if float(axis0 @ axis1) < -0.95:
            return Refusal("UNREACHABLE", "the tool would have to flip over along the line; move with path='joint'")
        span = float(np.linalg.norm(target - start))
        steps = max(1, math.ceil(span / LINE_STEP_M))
        q = current.astype(float).copy()
        sampled = [q]
        jump_limit = 4 * float(np.min(self.max_step)) * max(1.0, LINE_STEP_M / 0.005)
        for i in range(1, steps + 1):
            t = i / steps
            point = start + (target - start) * t
            axis = axis0 * (1 - t) + axis1 * t
            axis /= np.linalg.norm(axis)
            nxt, pos_err, ang_err = self.model.solve_ik(point, axis, q, self.lower, self.upper, iters=60)
            if pos_err > self.limits.position_tolerance_mm or ang_err > self.limits.angle_tolerance_deg:
                return Refusal(
                    "UNREACHABLE",
                    f"the straight line leaves the arm's reach {t:.0%} of the way (misses by {pos_err:.1f} mm)",
                    {"fraction": round(t, 2)},
                )
            if float(np.max(np.abs(nxt - q))) > jump_limit:
                return Refusal(
                    "UNREACHABLE",
                    f"the straight line crosses a singularity {t:.0%} of the way; the joints would jump",
                    {"fraction": round(t, 2)},
                )
            q = nxt
            sampled.append(q)
        waypoints: list[Vec] = []
        for a, b in itertools.pairwise(sampled):
            waypoints += interpolate(a, b, float(np.min(self.max_step)))
        return self.check_waypoints(current, waypoints, gripper)

    def plan_pose_with_fallback(
        self, current: Vec, target: Vec, direction: Vec | None, gripper: Vec | None = None, line: bool = False
    ) -> Plan | Refusal:
        """Plan to target; on refusal, attach the farthest checked-safe pose on the straight line toward it."""
        plan = self.plan_pose(current, target, direction, gripper, line)
        if not isinstance(plan, Refusal) or plan.code == "BAD_TARGET":
            return plan
        height = (float(target[2]) - self.model.floor_z) * 1000
        if plan.code == "TABLE_CLEARANCE" and height < self.limits.planning_clearance_mm:
            # The target itself is too low: the useful alternative is right above it, at the lowest allowed height.
            # (The straight line from the current tool point may pass where the tool cannot point down at all.)
            # Parts below the tool point (a claw, a camera) can need more than the tool's limit: search upward for
            # the lowest whole millimetre that plans, up to RAISE_SEARCH_MM above the limit.
            def at(z_mm: float) -> Vec:
                p = target.copy()
                p[2] = self.model.floor_z + z_mm / 1000
                return np.round(p * 10000) / 10000

            def ok(z_mm: float) -> bool:
                return isinstance(self.plan_pose(current, at(z_mm), direction, gripper, line), Plan)

            low = float(math.ceil(self.limits.planning_clearance_mm + 1))
            found: float | None = low if ok(low) else None
            bad = low
            z = low + RAISE_STEP_MM
            while found is None and z <= low + RAISE_SEARCH_MM:  # high targets can be out of reach: scan up
                if ok(z):
                    found = z
                else:
                    bad, z = z, z + RAISE_STEP_MM
            if found is not None:
                while found - bad > 1:
                    mid = float(math.ceil((bad + found) / 2))
                    bad, found = (bad, mid) if ok(mid) else (mid, found)
            if found is not None:
                raised = at(found)
                plan.suggestion = {
                    "x_mm": _mm(float(raised[0])),
                    "y_mm": _mm(float(raised[1])),
                    "z_mm": _mm(float(raised[2]) - self.model.floor_z),
                    "tool_down": direction is not None,
                    "path": "line" if line else "joint",
                    "kind": "raised",
                    "note": "the target's x and y at the lowest height plans allow; send it with the same tool_down "
                    "and path",
                }
                return plan
        start, _ = self.model.tool(current)
        good: Vec | None = None
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = (lo + hi) / 2
            point = np.round((start + (target - start) * mid) * 10000) / 10000  # 0.1 mm, what the model sends back
            if isinstance(self.plan_pose(current, point, direction, gripper, line), Plan):
                lo, good = mid, point
            else:
                hi = mid
        if good is not None and lo > 0.02:
            plan.suggestion = {
                "x_mm": _mm(float(good[0])),
                "y_mm": _mm(float(good[1])),
                "z_mm": _mm(float(good[2]) - self.model.floor_z),
                "tool_down": direction is not None,
                "path": "line" if line else "joint",
                "kind": "on_the_way",
                "fraction": round(lo, 2),
                "note": f"farthest checked-safe point on the straight line toward the target ({lo:.0%} of the way); "
                "send it with the same tool_down and path",
            }
        return plan

    def describe(self) -> dict[str, Any]:
        lim = self.limits
        joints: dict[str, Any] = {}
        for i, name in enumerate(self.config.joints):
            if self.model.hinge[i]:
                joints[name] = {
                    "min_deg": round(math.degrees(float(self.lower[i])), 1) if math.isfinite(self.lower[i]) else None,
                    "max_deg": round(math.degrees(float(self.upper[i])), 1) if math.isfinite(self.upper[i]) else None,
                }
            else:
                joints[name] = {"min_mm": _mm(float(self.lower[i])), "max_mm": _mm(float(self.upper[i]))}
        return {
            "robot": self.config.name,
            "frame": "world frame of the MJCF; millimetres; z is the height above the floor plane",
            "min_clearance_mm": lim.min_clearance_mm,
            "planning_clearance_mm": lim.planning_clearance_mm,
            "workspace_mm": {k: list(v) for k, v in lim.workspace_mm.items()},
            "max_joint_speed_dps": lim.max_joint_speed_dps,
            "joints": joints,
            "has_gripper": self.config.gripper is not None,
            "obstacle_clearance_mm": lim.obstacle_clearance_mm,
            "planning_obstacle_mm": lim.planning_obstacle_mm,
            "self_clearance_mm": lim.self_clearance_mm,
            "obstacles": [
                {"name": o.name, "shape": o.shape, "size_mm": list(o.size_mm), "center_mm": list(o.center_mm)}
                for o in self.config.obstacles
            ],
            "refusal_codes": CODES,
        }
