"""Robot configuration: which MJCF, which joints, where the tool is, and the safety limits.

A config is a small TOML file. Paths are relative to the file. `mjcf` may also be `menagerie:<name>`, which resolves
to a MuJoCo Menagerie scene through the optional `robot_descriptions` package.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """The robot config is missing a field or names something the model does not have."""


@dataclass(frozen=True)
class Limits:
    """The safety envelope. Frozen at startup; the MCP surface has no way to change it."""

    min_clearance_mm: float = 20.0
    """Hard limit: the measured arm is halted if a moving collision geom or the tool point gets closer to the floor."""
    planning_margin_mm: float = 10.0
    """Plans keep this much extra clearance above the hard limit, so servo sag and tracking error stay inside it."""
    joint_margin_deg: float = 2.0
    """Planning keeps this far inside each joint's range."""
    max_step_deg: float = 3.0
    """Waypoint spacing: no joint moves more than this between two checked waypoints."""
    max_joint_speed_dps: float = 60.0
    workspace_mm: dict[str, tuple[float, float]] = field(default_factory=dict[str, tuple[float, float]])
    """Optional box for the tool point, e.g. {"x": (-400, 600)}. Missing axes are unbounded."""
    arrival_tolerance_mm: float | None = None
    """A motion whose tool point settles farther than this from the planned end reports TARGET_MISSED.
    Default: planning_margin_mm (at least 5 mm), the tracking error each config already budgets for."""
    obstacle_clearance_mm: float = 10.0
    """Hard limit: the measured arm is halted if a moving collision geom gets closer to a configured obstacle.
    Plans keep this plus planning_margin_mm, like the floor."""
    self_clearance_mm: float = 5.0
    """Plans keep every pair of arm links that can collide (and each link and the robot's fixed base) at least this
    far apart. 0 turns it off. Contacts stay the hard limit on the measured arm."""
    position_tolerance_mm: float = 1.0
    angle_tolerance_deg: float = 1.5

    @property
    def planning_clearance_mm(self) -> float:
        return self.min_clearance_mm + self.planning_margin_mm

    @property
    def arrival_tolerance(self) -> float:
        """How far the settled tool point may be from the planned end before a motion reports TARGET_MISSED."""
        return self.arrival_tolerance_mm if self.arrival_tolerance_mm is not None else max(self.planning_margin_mm, 5.0)

    @property
    def planning_obstacle_mm(self) -> float:
        return self.obstacle_clearance_mm + self.planning_margin_mm

    def __post_init__(self) -> None:
        for name in ("min_clearance_mm", "max_step_deg", "max_joint_speed_dps", "position_tolerance_mm"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ConfigError(f"limits.{name} must be a positive number, got {value!r}")
        if not (math.isfinite(self.obstacle_clearance_mm) and self.obstacle_clearance_mm >= 0):
            raise ConfigError("limits.obstacle_clearance_mm must be >= 0")
        if self.arrival_tolerance_mm is not None and not (
            math.isfinite(self.arrival_tolerance_mm) and self.arrival_tolerance_mm > 0
        ):
            raise ConfigError("limits.arrival_tolerance_mm must be a positive number")
        if not (math.isfinite(self.self_clearance_mm) and self.self_clearance_mm >= 0):
            raise ConfigError("limits.self_clearance_mm must be >= 0")
        if not (math.isfinite(self.planning_margin_mm) and self.planning_margin_mm >= 0):
            raise ConfigError("limits.planning_margin_mm must be >= 0")
        if not (math.isfinite(self.joint_margin_deg) and self.joint_margin_deg >= 0):
            raise ConfigError("limits.joint_margin_deg must be >= 0")
        for axis, bounds in self.workspace_mm.items():
            if axis not in ("x", "y", "z") or len(bounds) != 2 or not bounds[0] < bounds[1]:
                raise ConfigError(f"limits.workspace_mm.{axis} must be [low, high] with low < high")


@dataclass(frozen=True)
class Obstacle:
    """A static box, cylinder or sphere in the scene. Millimetres; z is the height of its centre above the floor."""

    name: str
    shape: str
    size_mm: tuple[float, ...]
    """box: [x, y, z] full extents; cylinder: [diameter, height] with a vertical axis; sphere: [diameter]."""
    center_mm: tuple[float, float, float]

    def __post_init__(self) -> None:
        sizes = {"box": 3, "cylinder": 2, "sphere": 1}
        if self.shape not in sizes:
            raise ConfigError(f"obstacle {self.name!r}: shape must be box, cylinder or sphere")
        if len(self.size_mm) != sizes[self.shape] or not all(math.isfinite(v) and v > 0 for v in self.size_mm):
            raise ConfigError(f"obstacle {self.name!r}: {self.shape} needs {sizes[self.shape]} positive size_mm values")
        if len(self.center_mm) != 3 or not all(math.isfinite(v) for v in self.center_mm):
            raise ConfigError(f"obstacle {self.name!r}: center_mm must be [x, y, z]")


@dataclass(frozen=True)
class Attachment:
    """A collision box fixed to one of the arm's bodies: a custom gripper, a camera, a cable clip. Millimetres, in
    that body's frame. It moves with the body, so every check keeps it clear of the floor, obstacles and the arm."""

    name: str
    body: str
    size_mm: tuple[float, float, float]
    """Full extents [x, y, z]."""
    center_mm: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.size_mm) != 3 or not all(math.isfinite(v) and v > 0 for v in self.size_mm):
            raise ConfigError(f"attachment {self.name!r}: size_mm must be 3 positive numbers")
        if len(self.center_mm) != 3 or not all(math.isfinite(v) for v in self.center_mm):
            raise ConfigError(f"attachment {self.name!r}: center_mm must be [x, y, z]")


@dataclass(frozen=True)
class Gripper:
    joints: tuple[str, ...]
    closed: tuple[float, ...]
    open: tuple[float, ...]
    actuator: str | None = None
    ctrl_closed: float | None = None
    ctrl_open: float | None = None


LANGS = ("en", "zh-TW")


@dataclass(frozen=True)
class Ui:
    """How results are presented to people. Nothing here widens the envelope."""

    lang: str = "en"
    """Language of `message_human` in refusals: en or zh-TW. `message` is always English, for models."""
    require_confirmation: bool = False
    """When true, motion tools only preview; a motion runs only through execute(plan_id)."""
    latch_stop: bool = False
    """When true, stop() latches: every motion is refused (STOP_LATCHED) until release_stop()."""

    def __post_init__(self) -> None:
        if self.lang not in LANGS:
            raise ConfigError(f"ui.lang must be one of {', '.join(LANGS)}, got {self.lang!r}")
        if not isinstance(self.require_confirmation, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("ui.require_confirmation must be true or false")
        if not isinstance(self.latch_stop, bool):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ConfigError("ui.latch_stop must be true or false")


@dataclass(frozen=True)
class RobotConfig:
    name: str
    mjcf: Path
    joints: tuple[str, ...]
    floor_geom: str
    tcp_site: str | None = None
    tcp_body: str | None = None
    tcp_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tool_axis: str = "z"
    """Axis of the tool frame that points out of the tool; `move_to(tool_down=True)` points it at the floor."""
    keyframe: str | None = None
    actuators: tuple[str, ...] = ()
    gravity_compensation: bool = False
    """Simulate the controller cancelling gravity on the arm joints (industrial and collaborative arms do this;
    hobby servos do not). Only affects the physics simulator."""
    """Position actuators for the arm joints, in the same order. Empty: the simulator moves joints kinematically."""
    gripper: Gripper | None = None
    obstacles: tuple[Obstacle, ...] = ()
    attachments: tuple[Attachment, ...] = ()
    limits: Limits = field(default_factory=Limits)
    ui: Ui = field(default_factory=Ui)

    def __post_init__(self) -> None:
        if not self.joints:
            raise ConfigError("arm.joints must list at least one joint")
        if (self.tcp_site is None) == (self.tcp_body is None):
            raise ConfigError("set exactly one of arm.tcp_site or arm.tcp_body")
        if self.tool_axis not in ("x", "y", "z", "-x", "-y", "-z"):
            raise ConfigError("arm.tool_axis must be one of x, y, z, -x, -y, -z")
        if self.actuators and len(self.actuators) != len(self.joints):
            raise ConfigError("arm.actuators must have one entry per joint, or be empty")
        names = [o.name for o in self.obstacles]
        if len(set(names)) != len(names):
            raise ConfigError("obstacle names must be unique")
        names = [a.name for a in self.attachments]
        if len(set(names)) != len(names):
            raise ConfigError("attachment names must be unique")


def _menagerie(name: str) -> Path:
    try:
        import importlib

        module = importlib.import_module(f"robot_descriptions.{name}_mj_description")
    except ImportError as exc:
        raise ConfigError(f"menagerie:{name} is not a known MuJoCo Menagerie robot: {exc}") from exc
    mjcf = Path(module.MJCF_PATH)
    scene = mjcf.parent / "scene.xml"
    return scene if scene.exists() else mjcf


def resolve_mjcf(value: str, base: Path) -> Path:
    if value.startswith("menagerie:"):
        return _menagerie(value.removeprefix("menagerie:"))
    path = (base / value).resolve()
    if not path.exists():
        raise ConfigError(f"model.mjcf: {path} does not exist")
    return path


def _require(table: dict[str, Any], key: str, where: str) -> Any:
    if key not in table:
        raise ConfigError(f"{where}.{key} is required")
    return table[key]


def from_dict(data: dict[str, Any], base: Path) -> RobotConfig:
    model = data.get("model", {})
    arm = data.get("arm", {})
    raw_limits = dict(data.get("limits", {}))
    if "workspace_mm" in raw_limits:
        raw_limits["workspace_mm"] = {k: (float(v[0]), float(v[1])) for k, v in raw_limits["workspace_mm"].items()}
    try:
        limits = Limits(**raw_limits)
    except TypeError as exc:
        raise ConfigError(f"[limits]: {exc}") from exc
    try:
        ui = Ui(**data.get("ui", {}))
    except TypeError as exc:
        raise ConfigError(f"[ui]: {exc}") from exc
    gripper = None
    if "gripper" in data:
        g = data["gripper"]
        gripper = Gripper(
            joints=tuple(_require(g, "joints", "gripper")),
            closed=tuple(float(v) for v in _require(g, "closed", "gripper")),
            open=tuple(float(v) for v in _require(g, "open", "gripper")),
            actuator=g.get("actuator"),
            ctrl_closed=g.get("ctrl_closed"),
            ctrl_open=g.get("ctrl_open"),
        )
        if not (len(gripper.joints) == len(gripper.closed) == len(gripper.open)):
            raise ConfigError("gripper.joints, gripper.closed and gripper.open must have the same length")
    obstacles: list[Obstacle] = []
    for i, o in enumerate(data.get("obstacles", [])):
        obstacles.append(
            Obstacle(
                name=str(o.get("name", f"obstacle_{i + 1}")),
                shape=str(_require(o, "shape", f"obstacles[{i}]")),
                size_mm=tuple(float(v) for v in _require(o, "size_mm", f"obstacles[{i}]")),
                center_mm=tuple(float(v) for v in _require(o, "center_mm", f"obstacles[{i}]")),  # type: ignore[arg-type]
            )
        )
    attachments: list[Attachment] = []
    for i, a in enumerate(data.get("attachments", [])):
        attachments.append(
            Attachment(
                name=str(a.get("name", f"attachment_{i + 1}")),
                body=str(_require(a, "body", f"attachments[{i}]")),
                size_mm=tuple(float(v) for v in _require(a, "size_mm", f"attachments[{i}]")),  # type: ignore[arg-type]
                center_mm=tuple(float(v) for v in _require(a, "center_mm", f"attachments[{i}]")),  # type: ignore[arg-type]
            )
        )
    return RobotConfig(
        name=str(data.get("name", "robot")),
        mjcf=resolve_mjcf(str(_require(model, "mjcf", "model")), base),
        floor_geom=str(_require(model, "floor_geom", "model")),
        keyframe=model.get("keyframe"),
        joints=tuple(_require(arm, "joints", "arm")),
        tcp_site=arm.get("tcp_site"),
        tcp_body=arm.get("tcp_body"),
        tcp_offset_m=tuple(float(v) for v in arm.get("tcp_offset_m", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
        tool_axis=str(arm.get("tool_axis", "z")),
        actuators=tuple(arm.get("actuators", ())),
        gravity_compensation=bool(arm.get("gravity_compensation", False)),
        gripper=gripper,
        obstacles=tuple(obstacles),
        attachments=tuple(attachments),
        limits=limits,
        ui=ui,
    )


def load(path: str | Path) -> RobotConfig:
    path = Path(path)
    if not path.exists():
        preset = Path(__file__).parent / "presets" / f"{path.name.removesuffix('.toml')}.toml"
        if preset.exists():
            path = preset
        else:
            raise ConfigError(f"{path} does not exist and is not a built-in preset ({', '.join(presets())})")
    with path.open("rb") as f:
        return from_dict(tomllib.load(f), path.parent)


def presets() -> list[str]:
    return sorted(p.stem for p in (Path(__file__).parent / "presets").glob("*.toml"))
