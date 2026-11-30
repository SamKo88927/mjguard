"""Decision records: turn a `mjguard serve --trace` JSONL into one record per call.

Each record answers: what was asked, what was decided, which layer refused it and why, whether the call followed
the previous refusal's suggestion, and (for motions that ran) how far the arm ended from the plan. `summarize`
counts them, e.g. how many refusals came with a suggestion, how many were followed, and how many of those then ran.

Schema `mjguard-decision-record/v1`, one JSON object per line:
    replay_id        stable for a given trace file (sha256 of line number and line, 16 hex digits)
    t, tool, arguments
    config_version   sha256 of the robot config passed with --config: which envelope was in force
    verdict          executed | previewed | refused | info | unknown
    refusal          {code, source, message, details, suggestion}; source from guard.SOURCES, "unknown" for a code
                     this version does not know (never mistaken for a guard verdict)
    followed_suggestion_of   replay_id of the previous refusal when this target is within 1 mm of its suggestion
    executes         on an execute(plan_id) call: replay_id of the preview that made the plan
    executed         the motion's measured outcome: waypoints, clearances, tool_tracking_error_mm, joint_error_deg,
                     servo_loads (when the transport reports them)
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .guard import SOURCES

SCHEMA = "mjguard-decision-record/v1"
FOLLOW_TOLERANCE_MM = 1.0
Record = dict[str, Any]


def config_version(path: Path | None) -> str | None:
    if path is None:
        return None
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _point(d: Any) -> tuple[float, float, float] | None:
    if not isinstance(d, dict):
        return None
    try:
        return (float(d["x_mm"]), float(d["y_mm"]), float(d["z_mm"]))  # pyright: ignore[reportUnknownArgumentType]
    except (KeyError, TypeError, ValueError):
        return None


def _verdict(result: Record) -> str:
    if isinstance(result.get("refusal"), dict) and result.get("ok") is not True:
        return "refused"
    if result.get("ok") is True:
        if isinstance(result.get("executed"), dict):  # a preview says "executed": false
            return "executed"
        if "plan_id" in result:
            return "previewed"
        return "info"
    return "unknown"


def to_records(lines: Iterable[str], cfg_version: str | None = None) -> Iterator[Record]:
    pending: tuple[tuple[float, float, float], str] | None = None
    previews: dict[str, str] = {}  # plan_id -> replay_id of the preview that made it
    for line_no, raw in enumerate(lines, start=1):
        raw = raw.strip()
        if not raw:
            continue
        rid = hashlib.sha256(f"{line_no}:{raw}".encode()).hexdigest()[:16]
        try:
            event = json.loads(raw)
            if not isinstance(event, dict):
                raise ValueError
        except ValueError:
            yield {"schema": SCHEMA, "replay_id": rid, "line": line_no, "error": "unparseable trace line"}
            continue
        result: Record = event.get("result") if isinstance(event.get("result"), dict) else {}  # type: ignore[assignment]
        arguments: Record = event.get("arguments") if isinstance(event.get("arguments"), dict) else {}  # type: ignore[assignment]
        record: Record = {
            "schema": SCHEMA,
            "replay_id": rid,
            "t": event.get("t"),
            "config_version": cfg_version,
            "tool": event.get("tool"),
            "arguments": arguments,
            "verdict": _verdict(result),
        }
        refusal = result.get("refusal") if isinstance(result.get("refusal"), dict) else None
        if refusal is not None:
            code = str(refusal.get("code"))
            record["refusal"] = {
                "code": code,
                "source": SOURCES.get(code, "unknown"),
                "message": refusal.get("message"),
                "details": refusal.get("details", {}),
                "suggestion": refusal.get("suggestion"),
            }
        if isinstance(result.get("executed"), dict):
            record["executed"] = result["executed"]
        if isinstance(result.get("plan_id"), str) and record["verdict"] == "previewed":
            previews[result["plan_id"]] = rid
        if event.get("tool") == "execute" and arguments.get("plan_id") in previews:
            record["executes"] = previews[arguments["plan_id"]]
        target = _point(arguments)
        if pending is not None and target is not None:
            point, from_id = pending
            record["followed_suggestion_of"] = from_id if math.dist(point, target) <= FOLLOW_TOLERANCE_MM else None
            pending = None
        suggestion = _point(refusal.get("suggestion")) if refusal is not None else None
        if suggestion is not None:
            pending = (suggestion, rid)
        yield record


def _stats(values: list[float]) -> Record | None:
    if not values:
        return None
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


ARM_STILL_TOOLS = {"gripper"}


def _ran_to_end(r: Record) -> bool:
    """A motion whose end says something about model vs arm: it ran every waypoint (executed, or TARGET_MISSED:
    ran but settled off target) and moved the arm. Stopped, paused and halted motions never reached their planned
    end; a gripper-only move leaves the arm where it was."""
    if not r.get("executed") or r.get("tool") in ARM_STILL_TOOLS:
        return False
    refusal = r.get("refusal")
    return r.get("verdict") == "executed" or (refusal is not None and refusal.get("code") == "TARGET_MISSED")


def summarize(records: list[Record]) -> Record:
    by_source: dict[str, int] = {}
    by_code: dict[str, int] = {}
    with_suggestion = followed = recovered = 0
    by_id = {r.get("replay_id"): r for r in records}
    executed_previews = {r["executes"] for r in records if r.get("executes") and r.get("verdict") == "executed"}
    tracking: list[float] = []
    joint_error: dict[str, list[float]] = {}
    for r in records:
        ref = r.get("refusal")
        if ref:
            by_source[ref["source"]] = by_source.get(ref["source"], 0) + 1
            by_code[ref["code"]] = by_code.get(ref["code"], 0) + 1
            if ref.get("suggestion"):
                with_suggestion += 1
        src = r.get("followed_suggestion_of")
        if src and src in by_id:
            followed += 1
            # Recovered: it ran, or it was a preview whose plan then ran through execute(plan_id).
            recovered += r["verdict"] == "executed" or r["replay_id"] in executed_previews
        executed = r.get("executed") or {}
        if not _ran_to_end(r):
            continue
        if isinstance(executed.get("tool_tracking_error_mm"), int | float):
            tracking.append(float(executed["tool_tracking_error_mm"]))
        for joint, err in (executed.get("joint_error_deg") or {}).items():
            joint_error.setdefault(joint, []).append(abs(float(err)))
    summary: Record = {
        "calls": sum(1 for r in records if "verdict" in r),
        "unparseable_lines": sum(1 for r in records if "error" in r),
        "executed": sum(1 for r in records if r.get("verdict") == "executed"),
        "refused": sum(by_source.values()),
        "refusals_by_source": dict(sorted(by_source.items())),
        "refusals_by_code": dict(sorted(by_code.items())),
        "refusals_with_suggestion": with_suggestion,
        "suggestions_followed": followed,
        "followed_and_executed": recovered,
    }
    if tracking:  # motions that ran to their end and moved the arm (see _ran_to_end)
        summary["tool_tracking_error_mm"] = _stats(tracking)
        summary["abs_joint_error_deg"] = {j: _stats(v) for j, v in joint_error.items()}
    return summary
