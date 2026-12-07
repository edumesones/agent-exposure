"""OTLP-JSON ingest, following the OpenTelemetry GenAI semantic conventions.

Spec: open-telemetry/semantic-conventions-genai v0.1.0 (2026-11), span
``gen_ai.execute_tool`` (status: Development). Spans are kept when
``gen_ai.operation.name == "execute_tool"``. Mapping:

==========================  ===========================================================
ToolCall field              Source
==========================  ===========================================================
call_id                     ``gen_ai.tool.call.id``, else the span id
session_id                  ``gen_ai.conversation.id``, else the trace id
timestamp                   ``startTimeUnixNano``
tool                        ``gen_ai.tool.name``
arguments                   ``gen_ai.tool.call.arguments`` (Opt-In; object or JSON string)
agent                       ``gen_ai.agent.name``
status                      ``denied`` when ``agent_exposure.tool.status == "denied"``
                            (not in the semconv); ``error`` when the span status is ERROR
                            or ``error.type`` is set; otherwise ``ok``
human_approved              ``agent_exposure.human_approved`` is ``true`` (bool or the
                            string "true"; not in the semconv)
==========================  ===========================================================

Accepts a single OTLP ``ExportTraceServiceRequest`` JSON document, or one per line
(the OpenTelemetry Collector file exporter format).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent_exposure.ingest.errors import IngestError
from agent_exposure.models import Status, ToolCall

_STATUS_ERROR = {2, "2", "STATUS_CODE_ERROR"}


def _any_value(value: dict[str, Any]) -> Any:
    """Decode an OTLP-JSON ``AnyValue``."""
    if "stringValue" in value:
        return value["stringValue"]
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        return int(value["intValue"])  # int64 is a string in OTLP-JSON
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "arrayValue" in value:
        return [_any_value(v) for v in value["arrayValue"].get("values", [])]
    if "kvlistValue" in value:
        return _attributes(value["kvlistValue"].get("values", []))
    if "bytesValue" in value:
        return value["bytesValue"]
    return None


def _attributes(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {item["key"]: _any_value(item.get("value", {})) for item in items}


def _arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
    return raw if isinstance(raw, dict) else {"_raw": raw}


def _status(span: dict[str, Any], attrs: dict[str, Any]) -> Status:
    if str(attrs.get("agent_exposure.tool.status", "")).lower() == "denied":
        return Status.DENIED
    if span.get("status", {}).get("code") in _STATUS_ERROR or "error.type" in attrs:
        return Status.ERROR
    return Status.OK


def _is_true(value: Any) -> bool:
    """Only an explicit true approves: a string "false" must not count as approval."""
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _span_to_call(span: dict[str, Any]) -> ToolCall | None:
    attrs = _attributes(span.get("attributes", []))
    if attrs.get("gen_ai.operation.name") != "execute_tool":
        return None
    start_ns = int(span["startTimeUnixNano"])
    return ToolCall(
        call_id=str(attrs.get("gen_ai.tool.call.id") or span["spanId"]),
        session_id=str(attrs.get("gen_ai.conversation.id") or span["traceId"]),
        timestamp=datetime.fromtimestamp(start_ns / 1e9, tz=UTC),
        tool=str(attrs.get("gen_ai.tool.name") or span.get("name", "")),
        arguments=_arguments(attrs.get("gen_ai.tool.call.arguments")),
        status=_status(span, attrs),
        agent=attrs.get("gen_ai.agent.name"),
        human_approved=_is_true(attrs.get("agent_exposure.human_approved")),
    )


def _documents(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    try:
        yield 1, json.loads(text)
        return
    except json.JSONDecodeError:
        pass
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                yield lineno, json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{path}:{lineno}: invalid JSON: {exc}") from exc


def read_otlp(path: Path) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for lineno, doc in _documents(path):
        if not isinstance(doc, dict):
            raise IngestError(f"{path}:{lineno}: expected an OTLP JSON object")
        try:
            for resource_spans in doc.get("resourceSpans", []):
                for scope_spans in resource_spans.get("scopeSpans", []):
                    for span in scope_spans.get("spans", []):
                        call = _span_to_call(span)
                        if call is not None:
                            calls.append(call)
        except (
            AttributeError, KeyError, TypeError, ValueError, OSError, OverflowError,
            ValidationError,
        ) as exc:  # fmt: skip
            raise IngestError(f"{path}:{lineno}: invalid OTLP span: {exc}") from exc
    return calls
