"""Trace ingestion: turn trace files into ``ToolCall`` objects."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from agent_exposure.ingest.errors import IngestError
from agent_exposure.ingest.jsonl import read_jsonl
from agent_exposure.ingest.otlp import read_otlp
from agent_exposure.models import ToolCall

Format = Literal["jsonl", "otlp"]

__all__ = ["Format", "IngestError", "load", "read_jsonl", "read_otlp"]


def load(path: Path, fmt: Format) -> list[ToolCall]:
    """Read tool calls from ``path``, sorted by timestamp."""
    calls = read_jsonl(path) if fmt == "jsonl" else read_otlp(path)
    return sorted(calls, key=lambda c: (c.timestamp, c.call_id))
