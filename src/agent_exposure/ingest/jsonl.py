"""Native JSONL format: one ``ToolCall`` JSON object per line.

Blank lines and lines starting with ``#`` are ignored, so files can carry a header.
Fields: ``call_id``, ``session_id``, ``timestamp`` (ISO 8601 with timezone), ``tool``,
``arguments`` (object), ``status`` (ok|error|denied), ``agent``, ``human_approved``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from agent_exposure.ingest.errors import IngestError
from agent_exposure.models import ToolCall


def read_jsonl(path: Path) -> list[ToolCall]:
    calls: list[ToolCall] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                calls.append(ToolCall.model_validate_json(line))
            except ValidationError as exc:
                raise IngestError(f"{path}:{lineno}: invalid tool call: {exc}") from exc
    return calls
