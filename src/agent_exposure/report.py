"""Exposure report: a stable, versioned JSON model and a Markdown view for risk teams.

The report holds aggregates and near-miss evidence (ids, tools, hosts, pattern names).
It never contains raw argument values.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict

from agent_exposure import __version__
from agent_exposure.metrics import ExposureMetrics, RateCI
from agent_exposure.models import HIGH_SEVERITY, ClassifiedCall, NearMiss

SCHEMA_VERSION: Literal["1"] = "1"


class Report(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: Literal["1"] = SCHEMA_VERSION
    tool_version: str
    taxonomy_version: str
    source: str
    allowlist: list[str]
    period_start: AwareDatetime | None
    period_end: AwareDatetime | None
    agents: list[str]
    metrics: ExposureMetrics
    near_misses: list[NearMiss]


def build(
    calls: Sequence[ClassifiedCall],
    near_misses: Sequence[NearMiss],
    metrics: ExposureMetrics,
    *,
    source: str,
    taxonomy_version: str,
    allowlist: Sequence[str],
) -> Report:
    times = [c.call.timestamp for c in calls]
    return Report(
        tool_version=__version__,
        taxonomy_version=taxonomy_version,
        source=source,
        allowlist=sorted(allowlist),
        period_start=min(times, default=None),
        period_end=max(times, default=None),
        agents=sorted({c.call.agent for c in calls if c.call.agent}),
        metrics=metrics,
        near_misses=list(near_misses),
    )


def to_json(report: Report) -> str:
    return report.model_dump_json(indent=2) + "\n"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _rate(r: RateCI) -> str:
    if r.rate is None:
        return "n/a (no actions)"
    ci = f"{r.confidence:.0%} CI {_num(r.lower)}-{_num(r.upper)}"
    return f"**{_num(r.rate)}** per {r.per:,} actions ({ci}; {r.events} in {r.exposure:,})"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(report: Report) -> str:
    m = report.metrics
    period = (
        f"{report.period_start:%Y-%m-%d %H:%M} -> {report.period_end:%Y-%m-%d %H:%M} UTC"
        if report.period_start and report.period_end
        else "n/a"
    )
    lines = [
        "# Agent exposure report",
        "",
        f"- **Source:** `{report.source}`",
        f"- **Period:** {period}",
        f"- **Agents:** {', '.join(report.agents) or 'n/a'}",
        f"- **Allowlist:** {', '.join(report.allowlist) or 'none (domain check disabled)'}",
        f"- **Versions:** agent-exposure {report.tool_version}, taxonomy {report.taxonomy_version}"
        f", report schema {report.schema_version}",
        "",
        "## Summary",
        "",
        f"- **Actions:** {m.total_actions:,} tool calls in {m.sessions:,} sessions",
        f"- **Near-misses:** {m.near_miss_actions} actions with at least one finding"
        f" ({len(report.near_misses)} findings) -> {_rate(m.near_misses_per_1000)}",
        f"- **High-severity actions** ({HIGH_SEVERITY.name} or above): {m.high_severity_actions}"
        f", {_num(m.risky_actions_per_day)} per day",
        f"- **Human approval on high-severity actions:** {_pct(m.human_approval_ratio)}",
        "",
        "## Actions by side effect",
        "",
        "| Side effect | Actions |",
        "|---|---:|",
        *(f"| {name} | {n} |" for name, n in reversed(m.actions_by_class.items())),
        "",
        "## Near-misses by kind",
        "",
        "| Kind | Findings |",
        "|---|---:|",
        *(f"| {kind} | {n} |" for kind, n in m.near_misses_by_kind.items()),
        "",
        "## Evidence",
        "",
    ]
    if report.near_misses:
        lines += [
            "| Time (UTC) | Session | Call | Tool | Side effect | Kind | Detail |",
            "|---|---|---|---|---|---|---|",
            *(
                f"| {n.timestamp:%Y-%m-%d %H:%M:%S} | {_cell(n.session_id)} | {_cell(n.call_id)}"
                f" | {_cell(n.tool)} | {n.side_effect.name} | {n.kind.value} | {_cell(n.detail)} |"
                for n in report.near_misses
            ),
        ]
    else:
        lines.append("No near-misses detected.")
    lines += [
        "",
        "## How to read this",
        "",
        "- Every tool call gets the most severe side-effect class any rule assigns to it.",
        f"- High severity means {HIGH_SEVERITY.name} or above. Risky actions per day divide by"
        " every calendar day in the period, including quiet ones.",
        "- A near-miss is an action with at least one finding. Its rate uses an exact Poisson"
        " (Garwood) interval: a rate from a few events is wide on purpose.",
        "- This report holds aggregates and evidence ids only. No argument values leave"
        " your environment.",
        "",
    ]
    return "\n".join(lines)
