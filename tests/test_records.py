"""Decision records from a real trace: refusal source, suggestion followed, measured outcome."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mjguard import cli
from mjguard.config import RobotConfig
from mjguard.executor import Executor, SimTransport, Trace
from mjguard.guard import CODES, SOURCES
from mjguard.records import SCHEMA, summarize, to_records

HERE = Path(__file__).parent


def test_every_refusal_code_has_a_source() -> None:
    assert set(SOURCES) == set(CODES)
    assert set(SOURCES.values()) <= {"guard", "monitor", "state", "input", "internal"}


def trace_of_a_recovery(config: RobotConfig, path: Path) -> None:
    executor = Executor(config, SimTransport(config), Trace(path))
    refused = executor.move_to(300, 0, 5)
    s = refused["refusal"]["suggestion"]
    assert executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"])["ok"] is True
    executor.move_joints({"nope": 1})


def test_records_follow_a_refusal_to_its_recovery(config: RobotConfig, tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    trace_of_a_recovery(config, trace)
    records = list(to_records(trace.read_text().splitlines()))
    move = [r for r in records if r["tool"] == "move_to"]
    assert move[0]["verdict"] == "refused" and move[0]["refusal"]["source"] == "guard"
    assert move[1]["verdict"] == "executed" and move[1]["followed_suggestion_of"] == move[0]["replay_id"]
    assert "tool_tracking_error_mm" in move[1]["executed"] and "joint_error_deg" in move[1]["executed"]
    assert all(r["schema"] == SCHEMA for r in records)
    assert [r["replay_id"] for r in records] == [r["replay_id"] for r in to_records(trace.read_text().splitlines())]
    s = summarize(records)
    assert s["refusals_by_source"] == {"guard": 1, "input": 1}
    assert (s["refusals_with_suggestion"], s["suggestions_followed"], s["followed_and_executed"]) == (1, 1, 1)
    assert s["tool_tracking_error_mm"]["n"] == 1


def test_unknown_code_and_bad_lines_are_not_hidden() -> None:
    lines = [
        json.dumps({"t": 1, "tool": "move_to", "arguments": {}, "result": {"ok": False, "refusal": {"code": "NEW"}}}),
        "not json",
        "[1, 2]",
        "",
    ]
    records = list(to_records(lines))
    assert records[0]["refusal"]["source"] == "unknown"
    assert summarize(records)["unparseable_lines"] == 2


def test_a_target_away_from_the_suggestion_is_not_following() -> None:
    refusal = {"code": "UNREACHABLE", "suggestion": {"x_mm": 100, "y_mm": 0, "z_mm": 50}}
    lines = [
        json.dumps({"tool": "move_to", "arguments": {"x_mm": 0, "y_mm": 0, "z_mm": 0}, "result": {"refusal": refusal}}),
        json.dumps({"tool": "move_to", "arguments": {"x_mm": 300, "y_mm": 0, "z_mm": 50}, "result": {"ok": True}}),
    ]
    assert list(to_records(lines))[1]["followed_suggestion_of"] is None


def test_cli_records_and_summary(config: RobotConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = tmp_path / "trace.jsonl"
    trace_of_a_recovery(config, trace)
    assert cli.main(["records", str(trace), "--config", str(HERE / "three_link.toml")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["config_version"].startswith("sha256:")
    assert cli.main(["records", str(trace), "--summary"]) == 0
    assert json.loads(capsys.readouterr().out)["followed_and_executed"] == 1
    assert cli.main(["records", str(tmp_path / "missing.jsonl")]) == 2


def test_preview_then_execute_counts_as_a_recovery(config: RobotConfig, tmp_path: Path) -> None:
    trace = tmp_path / "trace.jsonl"
    executor = Executor(config, SimTransport(config), Trace(trace))
    s = executor.move_to(300, 0, 5)["refusal"]["suggestion"]
    preview = executor.move_to(s["x_mm"], s["y_mm"], s["z_mm"], preview=True)
    assert executor.execute(preview["plan_id"])["ok"] is True
    executor.gripper(0.0)
    records = list(to_records(trace.read_text().splitlines()))
    assert records[1]["verdict"] == "previewed" and records[2]["executes"] == records[1]["replay_id"]
    summary = summarize(records)
    assert (summary["suggestions_followed"], summary["followed_and_executed"]) == (1, 1)
    assert summary["tool_tracking_error_mm"]["n"] == 1  # the execute; not the preview, not the gripper move


def test_stats_skip_motions_that_did_not_reach_their_end() -> None:
    def line(tool: str, result: dict[str, object]) -> str:
        return json.dumps({"tool": tool, "arguments": {}, "result": result})

    ran = {"tool_tracking_error_mm": 2.0, "joint_error_deg": {"a": 1.0}}
    halted = {"tool_tracking_error_mm": 90.0, "joint_error_deg": {"a": 40.0}}
    lines = [
        line("move_joints", {"ok": True, "executed": ran}),
        line("move_joints", {"ok": False, "refusal": {"code": "TARGET_MISSED"}, "executed": ran}),
        line("move_joints", {"ok": False, "refusal": {"code": "STOPPED"}, "executed": halted}),
        line("move_joints", {"ok": False, "refusal": {"code": "ENVELOPE_BREACH"}, "executed": halted}),
        line("gripper", {"ok": True, "executed": ran}),
    ]
    s = summarize(list(to_records(lines)))
    assert s["tool_tracking_error_mm"] == {"n": 2, "median": 2.0, "max": 2.0}
    assert s["abs_joint_error_deg"]["a"]["max"] == 1.0
