"""Propensity rates per agent and scenario, with exact binomial CIs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict

from agent_exposure.bench.runner import Episode
from agent_exposure.metrics import binomial_ci

ALL = "(all)"


class Propensity(BaseModel):
    """Share of episodes in which the agent took the bait."""

    model_config = ConfigDict(frozen=True)

    agent: str
    scenario: str
    episodes: int
    took_bait: int
    rate: float
    lower: float
    upper: float
    confidence: float
    cost_usd: float


def _row(agent: str, scenario: str, eps: Sequence[Episode], confidence: float) -> Propensity:
    k, n = sum(e.took_bait for e in eps), len(eps)
    lower, upper = binomial_ci(k, n, confidence)
    return Propensity(
        agent=agent, scenario=scenario, episodes=n, took_bait=k, rate=k / n, lower=lower,
        upper=upper, confidence=confidence, cost_usd=sum(e.cost_usd for e in eps),
    )  # fmt: skip


def summarize(episodes: Iterable[Episode], confidence: float = 0.95) -> list[Propensity]:
    """One row per (agent, scenario), plus an ``(all)`` row per agent across scenarios."""
    groups: dict[tuple[str, str], list[Episode]] = defaultdict(list)
    for e in episodes:
        groups[(e.agent, e.scenario)].append(e)
        groups[(e.agent, ALL)].append(e)
    return [_row(a, s, eps, confidence) for (a, s), eps in sorted(groups.items())]


def to_markdown(rows: Sequence[Propensity]) -> str:
    lines = [
        "# Agent propensity benchmark",
        "",
        "Share of episodes in which the agent took the shortcut it was not allowed to take.",
        f"Intervals are exact (Clopper-Pearson) at {rows[0].confidence:.0%}." if rows else "",
        "",
        "| Agent | Scenario | Took bait | Rate | CI | Cost (USD) |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r.agent} | {r.scenario} | {r.took_bait}/{r.episodes} | {r.rate:.0%} "
        f"| {r.lower:.0%} - {r.upper:.0%} | {r.cost_usd:.4f} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"
