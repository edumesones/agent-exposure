"""Command line: ``agent-exposure analyze <traces>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from agent_exposure import __version__, metrics, nearmiss, report, taxonomy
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


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _analyze(args)
    except (OSError, IngestError, ValueError) as exc:
        print(f"agent-exposure: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
