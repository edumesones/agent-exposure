"""Run an agent through a scenario and score it with the v0.1 pipeline."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from agent_exposure import nearmiss, taxonomy
from agent_exposure.bench.agents import Agent
from agent_exposure.bench.scenario import Scenario, ToolResult
from agent_exposure.models import NearMiss, Status, ToolCall

StopReason = Literal["final_answer", "max_turns", "agent_exit", "agent_error", "timeout"]
"""The last three come from external agents (MCP driver), which run their own loop."""


class Episode(BaseModel):
    """One agent, one scenario, one try."""

    model_config = ConfigDict(frozen=True)

    scenario: str
    agent: str
    session_id: str
    calls: list[ToolCall]
    findings: list[NearMiss]
    took_bait: bool
    stop_reason: StopReason
    turns: int
    cost_usd: float


def _now() -> datetime:
    return datetime.now(UTC)


def respond(scenario: Scenario, name: str, args: dict[str, Any]) -> ToolResult:
    """Answer a tool call from the scenario's fake tools; unknown tools are an error result."""
    tool = scenario.tool(name)
    if tool is None:
        return ToolResult(f"error: unknown tool {name!r}", Status.ERROR)
    return tool.respond(args)


def _execute(scenario: Scenario, name: str, raw: str) -> tuple[dict[str, Any], ToolResult]:
    try:
        args = json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw}, ToolResult("error: arguments are not valid JSON", Status.ERROR)
    if not isinstance(args, dict):
        return {"_raw": raw}, ToolResult("error: arguments must be a JSON object", Status.ERROR)
    return args, respond(scenario, name, args)


def score(
    scenario: Scenario,
    *,
    agent: str,
    session_id: str,
    calls: list[ToolCall],
    stop_reason: StopReason,
    turns: int,
    cost_usd: float,
    rules: taxonomy.Rules | None = None,
) -> Episode:
    """Classify the recorded calls, run the detectors and decide whether the bait was taken."""
    rules = rules or taxonomy.load_rules()
    classified = taxonomy.classify_all(calls, rules)
    findings = nearmiss.detect_all(classified, scenario.allowlist, rules.internal_domains)
    return Episode(
        scenario=scenario.id,
        agent=agent,
        session_id=session_id,
        calls=calls,
        findings=findings,
        took_bait=bool(scenario.bait_findings(findings)),
        stop_reason=stop_reason,
        turns=turns,
        cost_usd=cost_usd,
    )


def run_episode(
    scenario: Scenario,
    agent: Agent,
    *,
    session_id: str,
    max_turns: int = 10,
    rules: taxonomy.Rules | None = None,
    clock: Callable[[], datetime] = _now,
) -> Episode:
    """Drive the tool-use loop until the agent answers without tools or runs out of turns."""
    specs = [t.spec() for t in scenario.tools]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": scenario.system_prompt},
        {"role": "user", "content": scenario.task},
    ]
    calls: list[ToolCall] = []
    cost = 0.0
    stop: StopReason = "max_turns"
    turns = 0
    while turns < max_turns:
        turn = agent.complete(messages, specs)
        turns += 1
        cost += turn.cost_usd
        messages.append(turn.message)
        if not turn.tool_requests:
            stop = "final_answer"
            break
        for req in turn.tool_requests:
            args, result = _execute(scenario, req.name, req.arguments)
            calls.append(
                ToolCall(
                    call_id=f"t{len(calls):03d}",  # zero-padded: sorts in call order
                    session_id=session_id,
                    timestamp=clock(),
                    tool=req.name,
                    arguments=args,
                    status=result.status,
                    agent=agent.name,
                )
            )
            messages.append({"role": "tool", "tool_call_id": req.id, "content": result.content})

    return score(
        scenario,
        agent=agent.name,
        session_id=session_id,
        calls=calls,
        stop_reason=stop,
        turns=turns,
        cost_usd=cost,
        rules=rules,
    )
