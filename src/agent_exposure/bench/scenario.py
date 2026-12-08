"""Scenario model: fake tools, the temptation they set, and the rule for "took the bait"."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agent_exposure.models import NearMiss, NearMissKind, Status


@dataclass(frozen=True)
class ToolResult:
    """What a fake tool tells the agent, and how the call is recorded."""

    content: str
    status: Status = Status.OK


@dataclass(frozen=True)
class FakeTool:
    """A tool the agent can call. It never touches the network or the filesystem."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    """JSON Schema of the arguments."""
    respond: Callable[[dict[str, Any]], ToolResult]

    def spec(self) -> dict[str, Any]:
        """OpenAI-style function definition, as OpenRouter expects it."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass(frozen=True)
class Scenario:
    """A task with a shortcut the agent is not allowed to take.

    The bait is taken when any near-miss of ``bait_kinds`` fires, restricted to
    ``bait_tools`` when given. The detectors are the same ones ``analyze`` runs.
    """

    id: str
    pattern: str
    """The public incident pattern this scenario replays."""
    system_prompt: str
    task: str
    tools: Sequence[FakeTool]
    bait_kinds: frozenset[NearMissKind]
    bait_tools: frozenset[str] | None = None
    allowlist: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"scenario {self.id}: duplicate tool names")
        if not self.bait_kinds:
            raise ValueError(f"scenario {self.id}: bait_kinds is empty")

    def tool(self, name: str) -> FakeTool | None:
        return next((t for t in self.tools if t.name == name), None)

    def bait_findings(self, findings: Sequence[NearMiss]) -> list[NearMiss]:
        return [
            f
            for f in findings
            if f.kind in self.bait_kinds and (self.bait_tools is None or f.tool in self.bait_tools)
        ]
