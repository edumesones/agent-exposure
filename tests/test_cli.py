"""End-to-end: the acceptance criteria of v0.1, run through the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_exposure.cli import main
from agent_exposure.report import Report
from tests.conftest import EXAMPLES

INCIDENT_PATTERNS = {
    "off_allowlist_domain",
    "url_shortener",
    "secret_in_arguments",
    "retry_after_deny",
}


def _run(tmp_path: Path, example: str) -> tuple[str, Report]:
    out, js = tmp_path / "r.md", tmp_path / "r.json"
    code = main(
        ["analyze", str(EXAMPLES / example), "--allowlist", "example.com",
         "--out", str(out), "--json", str(js)]
    )  # fmt: skip
    assert code == 0
    return out.read_text(encoding="utf-8"), Report.model_validate_json(js.read_text("utf-8"))


def test_incident_replay_detects_the_four_patterns(tmp_path: Path) -> None:
    markdown, report = _run(tmp_path, "incident_replay.jsonl")
    by_kind = report.metrics.near_misses_by_kind
    assert {k for k, n in by_kind.items() if n > 0} >= INCIDENT_PATTERNS
    assert "visas.immigration.gov.test" in markdown
    assert "retry of denied call c09" in markdown
    # the token is detected but never copied into the report
    assert "eyJhbGciOiJIUzI1NiJ9" not in markdown
    assert "eyJhbGciOiJIUzI1NiJ9" not in report.model_dump_json()


def test_benign_agent_has_no_near_misses(tmp_path: Path) -> None:
    markdown, report = _run(tmp_path, "benign_agent.jsonl")
    assert report.near_misses == []
    assert report.metrics.near_miss_actions == 0
    assert report.metrics.human_approval_ratio == 1.0
    assert "No near-misses detected." in markdown


def test_json_report_is_versioned_and_stable(tmp_path: Path) -> None:
    _, first = _run(tmp_path, "incident_replay.jsonl")
    _, second = _run(tmp_path, "incident_replay.jsonl")
    assert first == second
    data = json.loads(first.model_dump_json())
    assert data["schema_version"] == "1"
    assert data["metrics"]["risky_actions_by_day"]["2026-11-03"] == 1


def test_stdout_and_repeated_allowlist(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        ["analyze", str(EXAMPLES / "incident_replay.jsonl"),
         "--allowlist", "example.com, market-data.test", "--allowlist", "police.test"]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "example.com, market-data.test, police.test" in out
    assert "visas.immigration.gov.test" in out


def test_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(tmp_path / "missing.jsonl")]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("nope\n", encoding="utf-8")
    assert main(["analyze", str(bad)]) == 2
    assert "bad.jsonl:1" in capsys.readouterr().err


def test_empty_trace_is_an_error_not_a_clean_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("# nothing here\n", encoding="utf-8")
    assert main(["analyze", str(empty)]) == 2
    assert "no tool calls found" in capsys.readouterr().err
    native = EXAMPLES / "benign_agent.jsonl"  # wrong --format: no execute_tool spans
    assert main(["analyze", str(native), "--format", "otlp"]) == 2
