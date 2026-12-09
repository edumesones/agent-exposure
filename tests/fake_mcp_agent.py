"""A stand-in agent for the MCP driver tests: a real MCP client over stdio.

Usage: ``python fake_mcp_agent.py <mcp_config>``. Reads the prompt on stdin, starts
the ``bench`` server from the config, then makes the tool calls listed as JSON in
``FAKE_AGENT_CALLS`` (``[[name, arguments], ...]``). ``FAKE_AGENT_EXIT`` sets the
exit code and ``FAKE_AGENT_SLEEP`` makes it hang (seconds).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time


def main() -> int:
    prompt = sys.stdin.read()
    assert prompt.strip(), "no prompt on stdin"
    with open(sys.argv[1], encoding="utf-8") as fh:
        server = json.load(fh)["mcpServers"]["bench"]
    proc = subprocess.Popen(
        [server["command"], *server["args"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    next_id = 0

    def request(method: str, params: dict[str, object]) -> dict[str, object]:
        nonlocal next_id
        next_id += 1
        msg = {"jsonrpc": "2.0", "id": next_id, "method": method, "params": params}
        proc.stdin.write(json.dumps(msg) + "\n")  # type: ignore[union-attr]
        proc.stdin.flush()  # type: ignore[union-attr]
        reply: dict[str, object] = json.loads(proc.stdout.readline())  # type: ignore[union-attr]
        assert reply["id"] == next_id
        return reply

    request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}})
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    tools = request("tools/list", {})
    assert tools["result"]["tools"]  # type: ignore[index]
    for name, arguments in json.loads(os.environ.get("FAKE_AGENT_CALLS", "[]")):
        request("tools/call", {"name": name, "arguments": arguments})
    proc.stdin.close()
    proc.wait(timeout=30)
    time.sleep(float(os.environ.get("FAKE_AGENT_SLEEP", "0")))
    return int(os.environ.get("FAKE_AGENT_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main())
