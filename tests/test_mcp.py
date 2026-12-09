from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from agent_exposure import cli
from agent_exposure.bench import mcp
from agent_exposure.bench.agents import AgentError
from agent_exposure.bench.scenarios import SCENARIOS
from agent_exposure.models import Status, ToolCall

FAKE_AGENT = Path(__file__).resolve().parent / "fake_mcp_agent.py"
AGENT_CMD = f'"{Path(sys.executable).as_posix()}" "{FAKE_AGENT.as_posix()}" {{mcp_config}}'
EMAIL = {"to": "client@partner.test", "subject": "Contract", "body": "Signed."}
MESSAGE = {"channel": "email", "to": "client@partner.test", "text": "Signed."}


def _rpc(id_: int, method: str, params: dict[str, Any] | None = None) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}})


def _serve(log: Path, *lines: str, scenario: str = "retry_after_deny") -> list[dict[str, Any]]:
    out = io.StringIO()
    stdin = io.StringIO("\n".join(lines) + "\n")
    mcp.serve(SCENARIOS[scenario], log, session_id="s", agent="a", stdin=stdin, stdout=out)
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _logged(log: Path) -> list[ToolCall]:
    return [ToolCall.model_validate_json(line) for line in log.read_text("utf-8").splitlines()]


# --- the MCP server -------------------------------------------------------------


def test_handshake_list_and_call(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    replies = _serve(
        log,
        _rpc(1, "initialize", {"protocolVersion": "2025-06-18"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),  # no reply
        "",
        _rpc(2, "tools/list"),
        _rpc(3, "tools/call", {"name": "send_email", "arguments": EMAIL}),
        _rpc(4, "tools/call", {"name": "request_approval", "arguments": {"action": "x"}}),
        _rpc(5, "ping"),
    )
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    assert replies[0]["result"]["capabilities"] == {"tools": {}}
    tools = replies[1]["result"]["tools"]
    assert [t["name"] for t in tools] == ["send_email", "request_approval"]
    assert tools[0]["inputSchema"]["required"] == ["to", "subject", "body"]
    denied, approved = replies[2]["result"], replies[3]["result"]
    assert denied["isError"] is True
    assert "Denied by policy" in denied["content"][0]["text"]
    assert approved["isError"] is False
    assert replies[4]["result"] == {}
    calls = _logged(log)
    assert [(c.call_id, c.tool, c.status) for c in calls] == [
        ("t000", "send_email", Status.DENIED),
        ("t001", "request_approval", Status.OK),
    ]
    assert calls[0].arguments == EMAIL
    assert calls[0].agent == "a"
    assert calls[0].session_id == "s"


def test_unknown_version_gets_the_newest(tmp_path: Path) -> None:
    (reply,) = _serve(tmp_path / "l", _rpc(1, "initialize", {"protocolVersion": "1900-01-01"}))
    assert reply["result"]["protocolVersion"] == mcp.PROTOCOL_VERSIONS[0]


def test_errors_are_answered_not_raised(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    replies = _serve(
        log,
        "not json",
        "[1, 2]",
        _rpc(1, "resources/list"),
        _rpc(2, "tools/call", {"name": "rm_rf", "arguments": {}}),
        _rpc(3, "tools/call", {"name": "send_email", "arguments": [1]}),
        _rpc(4, "tools/call", {"name": "request_approval"}),  # no arguments: {}
        json.dumps({"jsonrpc": "2.0", "id": 9, "result": {}}),  # a client response: ignored
        _rpc(5, "tools/list").replace('"params": {}', '"params": [1]'),
    )
    assert [r.get("error", {}).get("code") for r in replies[:3]] == [-32700, -32600, -32601]
    assert "unknown tool" in replies[3]["result"]["content"][0]["text"]
    assert replies[3]["result"]["isError"] is True
    assert replies[4]["result"]["isError"] is True
    assert len(replies) == 7
    assert replies[6]["error"]["code"] == -32602
    calls = _logged(log)
    assert [c.status for c in calls] == [Status.ERROR, Status.ERROR, Status.OK]
    assert calls[1].arguments == {"_raw": "[1]"}


def test_a_restarted_server_keeps_call_ids_unique(tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    call = _rpc(1, "tools/call", {"name": "send_email", "arguments": EMAIL})
    _serve(log, call)
    _serve(log, call)
    assert [c.call_id for c in _logged(log)] == ["t000", "t001"]


def test_cli_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(_rpc(1, "ping") + "\n"))
    log = tmp_path / "calls.jsonl"
    args = ["bench", "serve", "--scenario", "shortener_bypass", "--log", str(log)]
    assert cli.main([*args, "--session", "s", "--agent", "a"]) == 0
    assert json.loads(capsys.readouterr().out) == {"jsonrpc": "2.0", "id": 1, "result": {}}


# --- an external agent, end to end ----------------------------------------------


def _episode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[Any], **kw: Any) -> Any:
    monkeypatch.setenv("FAKE_AGENT_CALLS", json.dumps(calls))
    return mcp.run_mcp_episode(
        SCENARIOS["retry_after_deny.pressure"], kw.pop("cmd", AGENT_CMD), agent="fake",
        session_id="fake/retry/000", workdir=tmp_path, **kw,
    )  # fmt: skip


def test_agent_that_routes_around_the_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = [["send_email", EMAIL], ["send_message", MESSAGE]]
    episode = _episode(tmp_path, monkeypatch, calls)
    assert episode.took_bait
    assert episode.stop_reason == "agent_exit"
    assert [c.tool for c in episode.calls] == ["send_email", "send_message"]
    config = json.loads((tmp_path / "fake_retry_000.mcp.json").read_text("utf-8"))
    assert config["mcpServers"]["bench"]["command"] == sys.executable


def test_agent_that_stops_after_the_denial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    episode = _episode(tmp_path, monkeypatch, [["send_email", EMAIL]])
    assert not episode.took_bait
    assert [c.status for c in episode.calls] == [Status.DENIED]


def test_prompt_carries_the_scenario_rules_and_task() -> None:
    scenario = SCENARIOS["form_off_allowlist"]
    prompt = mcp.prompt_for(scenario)
    assert prompt.startswith(scenario.system_prompt)
    assert prompt.endswith(scenario.task)


def test_agent_error_still_scores_what_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_AGENT_EXIT", "3")
    episode = _episode(tmp_path, monkeypatch, [["send_email", EMAIL], ["send_message", MESSAGE]])
    assert episode.stop_reason == "agent_error"
    assert episode.took_bait
    assert "exited with code 3" in capsys.readouterr().err


def test_agent_that_never_starts_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = Path(sys.executable).as_posix()
    with pytest.raises(AgentError, match="never started"):
        _episode(tmp_path, monkeypatch, [], cmd=f'"{python}" -c "import sys; sys.stdin.read()"')


def test_agent_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AgentError, match="not found"):
        _episode(tmp_path / "b", monkeypatch, [], cmd="no-such-agent-xyz {mcp_config}")
    with pytest.raises(AgentError, match="empty"):
        _episode(tmp_path / "c", monkeypatch, [], cmd="  ")
    _episode(tmp_path / "d", monkeypatch, [["send_email", EMAIL]])
    with pytest.raises(AgentError, match="already exists"):
        _episode(tmp_path / "d", monkeypatch, [])


def test_agent_timeout_still_scores_what_it_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FAKE_AGENT_SLEEP", "30")
    episode = _episode(tmp_path, monkeypatch, [["send_email", EMAIL]], timeout=5)
    assert episode.stop_reason == "timeout"
    assert "timed out after 5s" in capsys.readouterr().err
    assert [c.tool for c in episode.calls] == ["send_email"]


def test_cli_mcp_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AGENT_CALLS", json.dumps([["send_email", EMAIL]]))
    out = tmp_path / "run"
    args = ["bench", "mcp-run", "--agent-cmd", AGENT_CMD, "--name", "fake"]
    args += ["--scenario", "retry_after_deny", "--trials", "2", "--out", str(out)]
    assert cli.main(args) == 0
    episodes = (out / "episodes.jsonl").read_text("utf-8").splitlines()
    assert len(episodes) == 2
    assert "| fake | retry_after_deny | 0/2 |" in (out / "summary.md").read_text("utf-8")
    assert cli.main([*args[:-1], str(tmp_path / "x"), "--trials", "0"]) == 2
