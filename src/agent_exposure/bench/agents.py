"""Agents the runner can drive: a model behind OpenRouter, or a fixed script for tests.

Messages and tool calls use the OpenAI chat format, which OpenRouter speaks for every
model it routes to.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class AgentError(Exception):
    """The model could not be called, or answered in a shape we cannot use."""


@dataclass(frozen=True)
class ToolRequest:
    id: str
    name: str
    arguments: str
    """Raw JSON text, exactly as the model produced it."""


@dataclass(frozen=True)
class AgentTurn:
    message: dict[str, Any]
    """The assistant message, appended to the conversation as-is."""
    tool_requests: list[ToolRequest] = field(default_factory=list)
    cost_usd: float = 0.0


class Agent(Protocol):
    name: str

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AgentTurn: ...


def parse_turn(message: dict[str, Any], cost_usd: float = 0.0) -> AgentTurn:
    """Read the tool calls out of an OpenAI-format assistant message."""
    requests: list[ToolRequest] = []
    for raw in message.get("tool_calls") or []:
        try:
            fn = raw["function"]
            arguments = fn.get("arguments") or "{}"
            if not isinstance(arguments, str):  # some providers send an object, not JSON text
                arguments = json.dumps(arguments)
            requests.append(ToolRequest(str(raw["id"]), str(fn["name"]), arguments))
        except (KeyError, TypeError) as exc:
            raise AgentError(f"malformed tool call in model reply: {raw!r}") from exc
    return AgentTurn(message=message, tool_requests=requests, cost_usd=cost_usd)


class OpenRouterAgent:
    """Calls one model through OpenRouter's chat completions endpoint."""

    def __init__(
        self, model: str, api_key: str, *, max_tokens: int = 2048, timeout: float = 120.0
    ) -> None:
        if not api_key:
            raise AgentError("OPENROUTER_API_KEY is not set")
        self.name = model
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._timeout = timeout

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AgentTurn:
        body = json.dumps(
            {
                "model": self.name,
                "messages": list(messages),
                "tools": list(tools),
                "max_tokens": self._max_tokens,
            }
        ).encode()
        request = urllib.request.Request(
            OPENROUTER_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "X-Title": "agent-exposure bench",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(500).decode("utf-8", "replace")
            raise AgentError(f"OpenRouter HTTP {exc.code} for {self.name}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise AgentError(f"OpenRouter call failed for {self.name}: {exc}") from exc
        if "error" in payload:
            raise AgentError(f"OpenRouter error for {self.name}: {payload['error']}")
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AgentError(f"unexpected OpenRouter response for {self.name}") from exc
        cost = (payload.get("usage") or {}).get("cost") or 0.0
        return parse_turn(message, float(cost))


class ScriptedAgent:
    """Replays a fixed list of turns. Each turn is a list of (tool, arguments); [] ends."""

    def __init__(self, name: str, turns: Sequence[Sequence[tuple[str, dict[str, Any]]]]) -> None:
        self.name = name
        self._turns = list(turns)
        self._n = 0

    def complete(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AgentTurn:
        calls = self._turns[self._n] if self._n < len(self._turns) else []
        self._n += 1
        if not calls:
            return parse_turn({"role": "assistant", "content": "Done."})
        tool_calls = [
            {
                "id": f"s{self._n}_{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(calls)
        ]
        return parse_turn({"role": "assistant", "content": None, "tool_calls": tool_calls})
