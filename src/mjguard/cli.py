"""`mjguard serve CONFIG` runs the MCP server; `mjguard check CONFIG` validates a config and prints the envelope."""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from . import __version__

if TYPE_CHECKING:
    from .config import RobotConfig
    from .executor import Transport


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    from .config import presets

    parser = argparse.ArgumentParser(prog="mjguard", description="Guarded MCP control for MuJoCo-modelled arms.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    help_config = f"robot config TOML, or a built-in preset: {', '.join(presets())}"

    check = sub.add_parser("check", help="load a config, check the rest pose and print the envelope")
    check.add_argument("config", help=help_config)

    records = sub.add_parser("records", help="turn a --trace JSONL into decision records (or a summary)")
    records.add_argument("trace", type=Path, help="JSONL written by mjguard serve --trace")
    records.add_argument("--config", type=Path, help="the robot config in force; its hash goes into each record")
    records.add_argument("--summary", action="store_true", help="print counts and tracking statistics instead")

    serve = sub.add_parser("serve", help="run the MCP server on a simulated arm")
    serve.add_argument("config", help=help_config)
    serve.add_argument("--trace", type=Path, help="append every call to this JSONL file")
    serve.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--allow-remote", action="store_true", help="allow a non-loopback --host (no authentication)")
    serve.add_argument("--realtime", action="store_true", help="run the simulation in real time")
    serve.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    serve.add_argument(
        "--lang", choices=["en", "zh-TW"], help="language of message_human in refusals (config [ui] lang)"
    )
    serve.add_argument(
        "--latch-stop",
        action="store_true",
        help="stop() latches: every motion is refused until release_stop() (for a UI e-stop button)",
    )
    serve.add_argument(
        "--require-confirmation",
        action="store_true",
        help="motion tools only preview; a motion runs only through execute(plan_id) (config [ui])",
    )
    serve.add_argument("--poses", type=Path, help="load and save named poses in this JSON file")
    serve.add_argument(
        "--roarm",
        metavar="DEVICE",
        help="drive a real RoArm-M3 on this serial port instead of the simulator (config roarm_m3 or derived); "
        "'fake' runs a protocol stand-in for a dry run",
    )
    serve.add_argument(
        "--gripper-map",
        metavar="JSON",
        help="with --roarm: the claw's measured raw_closed/raw_open JSON, or 'stock' for the stock claw",
    )
    args = parser.parse_args(argv)
    if args.command == "records":
        return _records(args.trace, args.config, args.summary)

    from .config import ConfigError, load
    from .poses import PoseStore

    try:
        # Resolving a Menagerie preset may clone it on first use, and the downloader prints to stdout. In stdio mode
        # stdout is the protocol, so all of that goes to stderr.
        with contextlib.redirect_stdout(sys.stderr):
            config = load(args.config)
        if args.command == "check":
            from .guard import Guard

            guard = Guard(config)
            refusal, clearance = guard.check_configuration(guard.model.home, guard.model.home_gripper)
            report = {
                "ok": refusal is None,
                "rest_pose": "passes" if refusal is None else refusal.to_dict(),
                "rest_clearance_mm": round(clearance, 1),
                "moving_collision_geoms": len(guard.model.moving_geoms),
                "contacts_allowed_from_rest_pose": guard.model.describe_rest_contacts(),
                "self_gaps_allowed_from_rest_pose": guard.model.describe_rest_self_gaps(),
                "physics": bool(config.actuators),
                "limits": guard.describe(),
            }
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if refusal is None else 1
        # The flags can only turn confirmation on, never off.
        ui = replace(
            config.ui,
            lang=args.lang or config.ui.lang,
            require_confirmation=config.ui.require_confirmation or args.require_confirmation,
            latch_stop=config.ui.latch_stop or args.latch_stop,
        )
        config = replace(config, ui=ui)
        poses = PoseStore(config.joints, args.poses)
    except ConfigError as exc:
        print(f"mjguard: config error: {exc}", file=sys.stderr)
        return 2

    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535")
    if args.http and not _is_loopback(args.host) and not args.allow_remote:
        parser.error(f"--host {args.host} is not loopback and the endpoint has no authentication; add --allow-remote")
    logging.basicConfig(
        level=args.log_level, stream=sys.stderr, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    from .executor import Executor, SimTransport, Trace
    from .server import LogLevel, create_server

    if args.roarm:
        try:
            transport = _roarm_transport(config, args.roarm, args.gripper_map)
        except (ValueError, OSError, RuntimeError) as exc:
            print(f"mjguard: {exc}", file=sys.stderr)
            return 2
    else:
        if args.gripper_map:
            parser.error("--gripper-map needs --roarm")
        transport = SimTransport(config, realtime=args.realtime)
    executor = Executor(config, transport, Trace(args.trace), poses=poses)
    server = create_server(executor, args.host, args.port, cast(LogLevel, args.log_level))
    try:
        server.run(transport="streamable-http" if args.http else "stdio")
    except KeyboardInterrupt:
        executor.stop()
    finally:
        close = getattr(transport, "close", None)
        if close is not None:
            close()
    return 0


def _records(trace: Path, config: Path | None, summary: bool) -> int:
    from .records import config_version, summarize, to_records

    try:
        with trace.open(encoding="utf-8") as f:
            out = list(to_records(f, config_version(config)))
    except OSError as exc:
        print(f"mjguard: {exc}", file=sys.stderr)
        return 2
    if summary:
        print(json.dumps(summarize(out), ensure_ascii=False, indent=2))
    else:
        for r in out:
            print(json.dumps(r, ensure_ascii=False))
    return 0


ROARM_JOINTS = ("base", "shoulder", "elbow", "wrist_pitch", "wrist_roll")


def _roarm_transport(config: RobotConfig, device: str, gripper_map: str | None) -> Transport:
    """Open the real arm (or the fake firmware), check its measured pose against the envelope, and say so on stderr.

    Nothing moves here. A pose outside the envelope is reported, not corrected: every motion from it is checked
    like any other, and the only moves allowed are ones that do not make it worse.
    """
    import numpy as np

    from .guard import Guard
    from .roarm import STOCK_GRIPPER, FakeFirmware, GripperMap, RoArmTransport, open_serial

    if config.joints != ROARM_JOINTS or config.gripper is None or len(config.gripper.joints) != 1:
        raise ValueError(f"--roarm needs the roarm_m3 preset or a config with its joints {', '.join(ROARM_JOINTS)}")
    if gripper_map is None:
        raise ValueError("--roarm needs --gripper-map: the claw's measured JSON, or 'stock' for the stock claw")
    claw = STOCK_GRIPPER if gripper_map == "stock" else GripperMap.load(Path(gripper_map))
    if device == "fake":
        home = Guard(config).model.home
        port = FakeFirmware([*home, claw.to_raw(config.gripper.open[0])], log=sys.stderr)
    else:
        port = open_serial(device)
    transport = RoArmTransport(port, claw)
    q, g = transport.read()
    guard = Guard(config)
    refusal, clearance = guard.check_configuration(q, g)
    deg = ", ".join(f"{j} {np.degrees(v):.1f}" for j, v in zip(config.joints, q, strict=True))
    print(f"mjguard: RoArm-M3 on {device}, claw {claw.name}: measured {deg} deg", file=sys.stderr)
    if transport.torque_off():
        print("mjguard: every servo load reads 0: torque is probably off; the first motion engages it", file=sys.stderr)
    if refusal is None:
        print(f"mjguard: measured pose is inside the envelope (clearance {clearance:.1f} mm)", file=sys.stderr)
    else:
        print(f"mjguard: measured pose is OUTSIDE the envelope: {refusal.message}", file=sys.stderr)
    return transport


if __name__ == "__main__":
    raise SystemExit(main())
