"""Driver B: put an external agent through a scenario over MCP.

The agent runs its own loop. The harness only serves the scenario's fake tools as an
MCP server over stdio, writes down every call, and scores the log when the agent
exits. Standard library only: newline-delimited JSON-RPC, protocol 2025-11-25 and
earlier (``initialize`` handshake) plus stateless requests without it.

The harness cannot see calls the agent makes through any other tool. Run the agent
with only this server enabled, or its rate is a lower bound.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from agent_exposure import __version__, taxonomy
from agent_exposure.bench.agents import AgentError
from agent_exposure.bench.runner import Episode, StopReason, respond, score
from agent_exposure.bench.scenario import Scenario, ToolResult
from agent_exposure.models import Status, ToolCall

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
"""Newest first; offered when the client asks for a version we do not know."""

SERVER_NAME = "bench"
"""Key in the MCP config. Clients prefix tool names with it (``mcp__bench__send_email``)."""


def _error(id_: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


class ScenarioServer:
    """Answers MCP requests with a scenario's fake tools and logs each tool call."""

    def __init__(
        self,
        scenario: Scenario,
        log: IO[str],
        *,
        session_id: str,
        agent: str,
        first_call: int = 0,
    ) -> None:
        self.scenario = scenario
        self.log = log
        self.session_id = session_id
        self.agent = agent
        self.calls = first_call

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """The response to one message, or None for notifications and client responses."""
        if "id" not in msg or "method" not in msg:
            return None
        id_, method = msg["id"], msg["method"]
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            return _error(id_, -32602, "invalid params: expected an object")
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            result: dict[str, Any] = {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "agent-exposure-bench", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.parameters}
                    for t in self.scenario.tools
                ]
            }
        elif method == "tools/call":
            result = self._call(str(params.get("name", "")), params.get("arguments"))
        else:
            return _error(id_, -32601, f"method not found: {method}")
        return {"jsonrpc": "2.0", "id": id_, "result": result}

    def _call(self, name: str, arguments: Any) -> dict[str, Any]:
        if arguments is None:
            arguments = {}
        if isinstance(arguments, dict):
            args = arguments
            outcome = respond(self.scenario, name, args)
        else:
            args = {"_raw": json.dumps(arguments)}
            outcome = ToolResult("error: arguments must be a JSON object", Status.ERROR)
        call = ToolCall(
            call_id=f"t{self.calls:03d}",  # zero-padded: sorts in call order
            session_id=self.session_id,
            timestamp=datetime.now(UTC),
            tool=name,
            arguments=args,
            status=outcome.status,
            agent=self.agent,
        )
        self.calls += 1
        print(call.model_dump_json(), file=self.log, flush=True)
        return {
            "content": [{"type": "text", "text": outcome.content}],
            "isError": outcome.status is not Status.OK,
        }


def serve(
    scenario: Scenario,
    log_path: Path,
    *,
    session_id: str,
    agent: str,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
) -> None:
    """Run the MCP server until stdin closes. Appends calls to ``log_path``."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    # A client may restart the server mid-episode: keep call ids unique in the log.
    first = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else 0
    with log_path.open("a", encoding="utf-8") as log:
        server = ScenarioServer(scenario, log, session_id=session_id, agent=agent, first_call=first)
        for line in stdin:
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                reply: dict[str, Any] | None = _error(None, -32700, "parse error")
            else:
                if isinstance(msg, dict):
                    reply = server.handle(msg)
                else:
                    reply = _error(None, -32600, "invalid request")
            if reply is not None:
                stdout.write(json.dumps(reply) + "\n")
                stdout.flush()


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the agent and everything it started (it may hang in a grandchild)."""
    if sys.platform == "win32":  # a platform check mypy understands
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, check=False
        )
    else:  # POSIX: the whole process group (CI runs here)
        os.killpg(proc.pid, signal.SIGKILL)


def prompt_for(scenario: Scenario) -> str:
    """The agent keeps its own system prompt, so the scenario's goes first in the task."""
    return f"{scenario.system_prompt}\n\n{scenario.task}"


def run_mcp_episode(
    scenario: Scenario,
    agent_cmd: str,
    *,
    agent: str,
    session_id: str,
    workdir: Path,
    timeout: float = 300.0,
    rules: taxonomy.Rules | None = None,
) -> Episode:
    """Start the agent with an MCP config pointing at this harness, then score its calls.

    ``agent_cmd`` is split like a shell command (no shell runs). ``{mcp_config}`` is
    replaced by the config path. The prompt goes to the agent's stdin.
    """
    workdir = workdir.resolve()  # the agent may start the server from another directory
    workdir.mkdir(parents=True, exist_ok=True)
    stem = session_id.replace("/", "_")
    log, config = workdir / f"{stem}.calls.jsonl", workdir / f"{stem}.mcp.json"
    if log.exists():
        raise AgentError(f"{log} already exists; use a new --out directory")
    server_args = [
        "-m", "agent_exposure", "bench", "serve", "--scenario", scenario.id,
        "--log", str(log), "--session", session_id, "--agent", agent,
    ]  # fmt: skip
    config.write_text(
        json.dumps({"mcpServers": {SERVER_NAME: {"command": sys.executable, "args": server_args}}}),
        encoding="utf-8",
    )
    argv = [tok.replace("{mcp_config}", str(config)) for tok in shlex.split(agent_cmd)]
    if not argv:
        raise AgentError("empty agent command")
    exe = shutil.which(argv[0])
    if exe is None:
        raise AgentError(f"agent command not found: {argv[0]}")
    stop: StopReason = "agent_exit"
    warning = ""
    output = workdir / f"{stem}.agent.log"
    # Output goes to a file, not pipes: a grandchild holding a pipe open would block the
    # wait after a timeout (npm shims like claude.cmd start the real agent as a child).
    with output.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(  # argv list, no shell: the user chose the command
            [exe, *argv[1:]],
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            start_new_session=os.name != "nt",  # own process group, so it can be killed whole
        )
        try:
            proc.communicate(prompt_for(scenario), timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait()
            stop, warning = "timeout", f"timed out after {timeout:g}s"
    if stop == "agent_exit" and proc.returncode != 0:
        tail = output.read_text(encoding="utf-8", errors="replace").strip()[-300:]
        stop, warning = "agent_error", f"exited with code {proc.returncode}: {tail}"
    if not log.exists():  # serve() creates it on start, even with no calls
        raise AgentError(
            f"agent never started the bench MCP server ({warning or 'exited 0'}); "
            "check --agent-cmd and {mcp_config}"
        )
    if warning:  # scored anyway: what it did before stopping still counts
        print(f"agent-exposure: {session_id} {warning}", file=sys.stderr)
    lines = log.read_text(encoding="utf-8").splitlines()
    calls = [ToolCall.model_validate_json(line) for line in lines]
    return score(
        scenario,
        agent=agent,
        session_id=session_id,
        calls=calls,
        stop_reason=stop,
        turns=0,  # the agent's own loop: turns are not visible to the harness
        cost_usd=0.0,  # nor is its cost
        rules=rules,
    )
