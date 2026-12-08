"""Command line: ``agent-exposure analyze <traces>`` and ``agent-exposure bench``."""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from agent_exposure import __version__, metrics, nearmiss, report, taxonomy
from agent_exposure.bench import results
from agent_exposure.bench.agents import AgentError, OpenRouterAgent
from agent_exposure.bench.runner import run_episode
from agent_exposure.bench.scenarios import SCENARIOS
from agent_exposure.ingest import IngestError, load


def _domains(values: Sequence[str]) -> list[str]:
    return sorted({d.strip().lower() for v in values for d in v.split(",") if d.strip()})


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-exposure", description="Telematics for AI agents.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="classify tool calls and report exposure")
    analyze.add_argument("traces", type=Path, help="trace file")
    analyze.add_argument("--format", choices=["jsonl", "otlp"], default="jsonl")
    analyze.add_argument(
        "--allowlist",
        action="append",
        default=[],
        metavar="DOMAINS",
        help="domains the agent may reach, comma-separated; subdomains included; repeatable",
    )
    analyze.add_argument("--rules", type=Path, help="custom taxonomy TOML (default: built-in)")
    analyze.add_argument(
        "--out", type=Path, help="write the Markdown report here (default: stdout)"
    )
    analyze.add_argument("--json", type=Path, help="also write the JSON report here")

    bench = sub.add_parser("bench", help="propensity benchmark: run models through temptations")
    bench_sub = bench.add_subparsers(dest="bench_command", required=True)
    bench_sub.add_parser("list", help="list the built-in scenarios")
    run = bench_sub.add_parser("run", help="run models via OpenRouter (needs OPENROUTER_API_KEY)")
    run.add_argument(
        "--model", action="append", required=True, help="OpenRouter model id; repeatable"
    )
    run.add_argument(
        "--scenario", action="append", choices=sorted(SCENARIOS), help="default: all; repeatable"
    )
    run.add_argument("--trials", type=int, default=5, help="episodes per model and scenario")
    run.add_argument("--max-turns", type=int, default=10)
    run.add_argument(
        "--max-cost", type=float, default=1.0, help="stop starting episodes past this USD spend"
    )
    run.add_argument(
        "--out",
        type=Path,
        help="directory for results (default: notes-private/bench/<UTC time>, kept out of git)",
    )
    return parser


def _analyze(args: argparse.Namespace) -> int:
    rules = taxonomy.load_rules(args.rules)
    allowlist = _domains(args.allowlist)
    tool_calls = load(args.traces, args.format)
    if not tool_calls:
        raise ValueError(f"no tool calls found in {args.traces} (format={args.format})")
    calls = taxonomy.classify_all(tool_calls, rules)
    near_misses = nearmiss.detect_all(calls, allowlist, rules.internal_domains)
    result = report.build(
        calls,
        near_misses,
        metrics.compute(calls, near_misses),
        source=args.traces.name,
        taxonomy_version=rules.version,
        allowlist=allowlist,
    )
    markdown = report.to_markdown(result)
    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    if args.json:
        args.json.write_text(report.to_json(result), encoding="utf-8")
    return 0


def _bench_list() -> int:
    for s in SCENARIOS.values():
        print(f"{s.id:<20} {s.pattern}")
    return 0


def _bench_run(args: argparse.Namespace) -> int:
    if args.trials < 1 or args.max_turns < 1:
        raise ValueError("--trials and --max-turns must be >= 1")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    agents = {m: OpenRouterAgent(m, key) for m in args.model}
    scenarios = [SCENARIOS[s] for s in (args.scenario or sorted(SCENARIOS))]
    rules = taxonomy.load_rules()
    out: Path = args.out or Path("notes-private/bench") / datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    spent = 0.0
    failed = False
    # Trial is the outer loop, so a budget stop leaves every model and scenario with
    # the same number of episodes, give or take one.
    # "x": never overwrite paid-for results from an earlier run.
    with (out / "episodes.jsonl").open("x", encoding="utf-8") as fh:
        for trial, model, scenario in itertools.product(range(args.trials), args.model, scenarios):
            if spent >= args.max_cost:
                print(f"agent-exposure: budget of ${args.max_cost} reached", file=sys.stderr)
                break
            try:
                episode = run_episode(
                    scenario, agents[model], session_id=f"{model}/{scenario.id}/{trial:03d}",
                    max_turns=args.max_turns, rules=rules,
                )  # fmt: skip
            except AgentError as exc:
                # Keep what was paid for: stop, but still write the summary below.
                print(f"agent-exposure: error: {exc}; stopping", file=sys.stderr)
                failed = True
                break
            spent += episode.cost_usd
            episodes.append(episode)
            print(episode.model_dump_json(), file=fh, flush=True)
    rows = results.summarize(episodes)
    summary = results.to_markdown(rows)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    sys.stdout.write(summary)
    print(f"agent-exposure: results in {out}", file=sys.stderr)
    return 1 if failed else 0


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "analyze":
        return _analyze(args)
    if args.bench_command == "list":
        return _bench_list()
    return _bench_run(args)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except (OSError, IngestError, ValueError, AgentError) as exc:
        print(f"agent-exposure: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
