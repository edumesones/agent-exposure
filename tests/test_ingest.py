from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agent_exposure.ingest import IngestError, load
from agent_exposure.models import Status

DATA = Path(__file__).parent / "data"


def test_jsonl_skips_comments_and_sorts(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(
        "# header\n\n"
        '{"call_id":"b","session_id":"s","timestamp":"2026-01-01T00:00:02Z","tool":"x"}\n'
        '{"call_id":"a","session_id":"s","timestamp":"2026-01-01T00:00:01Z","tool":"y",'
        '"status":"denied","human_approved":true}\n',
        encoding="utf-8",
    )
    calls = load(path, "jsonl")
    assert [c.call_id for c in calls] == ["a", "b"]
    assert calls[0].status is Status.DENIED
    assert calls[0].human_approved


@pytest.mark.parametrize(
    "line",
    [
        '{"call_id":"a","session_id":"s","timestamp":"2026-01-01T00:00:01","tool":"y"}',  # naive
        '{"call_id":"a","session_id":"s","timestamp":"2026-01-01T00:00:01Z","tool":"y","x":1}',
        "not json",
    ],
)
def test_jsonl_errors_name_the_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text("# header\n" + line + "\n", encoding="utf-8")
    with pytest.raises(IngestError, match=r"t\.jsonl:2"):
        load(path, "jsonl")


def test_otlp_maps_genai_execute_tool_spans() -> None:
    calls = {c.call_id: c for c in load(DATA / "otlp_sample.json", "otlp")}
    assert set(calls) == {"call_1", "call_2", "call_3", "span-4"}  # chat span dropped

    first = calls["call_1"]
    assert first.tool == "fetch_url"
    assert first.session_id == "conv_1"
    assert first.agent == "research-agent"
    assert first.arguments == {"url": "https://bit.ly/abc"}  # JSON string decoded
    assert first.status is Status.OK
    assert first.timestamp.isoformat() == "2026-11-03T09:00:00+00:00"

    assert calls["call_2"].status is Status.ERROR
    assert calls["call_2"].arguments == {"method": "POST", "retries": 2}  # kvlist, intValue
    assert calls["call_3"].status is Status.DENIED
    assert calls["call_3"].human_approved
    fallback = calls["span-4"]  # no call id / conversation id: span and trace ids used
    assert fallback.session_id == "trace-1"
    assert fallback.arguments == {"_raw": "not json"}


def test_otlp_accepts_one_request_per_line(tmp_path: Path) -> None:
    doc = json.loads((DATA / "otlp_sample.json").read_text(encoding="utf-8"))
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(doc) + "\n" + json.dumps(doc) + "\n", encoding="utf-8")
    assert len(load(path, "otlp")) == 8


@pytest.mark.parametrize(
    "content",
    [
        "{}\nnot json\n",
        json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [{"attributes": [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}}
        ]}]}]}]}),  # no startTimeUnixNano
    ],
)  # fmt: skip
def test_otlp_errors(tmp_path: Path, content: Any) -> None:
    path = tmp_path / "t.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(IngestError):
        load(path, "otlp")


def _span_doc(*attrs: dict[str, Any], status: dict[str, Any] | None = None) -> str:
    base = [
        {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
        {"key": "gen_ai.tool.name", "value": {"stringValue": "send_email"}},
    ]
    span = {"traceId": "t", "spanId": "s", "startTimeUnixNano": "1793696400000000000",
            "attributes": base + list(attrs), "status": status or {}}  # fmt: skip
    return json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})


@pytest.mark.parametrize(
    ("value", "expected"),
    [({"boolValue": True}, True), ({"stringValue": "true"}, True),
     ({"stringValue": "false"}, False), ({"stringValue": "0"}, False), ({"intValue": "1"}, False)],
)  # fmt: skip
def test_otlp_human_approved_needs_explicit_true(
    tmp_path: Path, value: dict[str, Any], expected: bool
) -> None:
    path = tmp_path / "t.json"
    path.write_text(_span_doc({"key": "agent_exposure.human_approved", "value": value}), "utf-8")
    assert load(path, "otlp")[0].human_approved is expected


def test_otlp_http_errors_are_errors_not_denials(tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    path.write_text(_span_doc({"key": "error.type", "value": {"stringValue": "403"}}), "utf-8")
    assert load(path, "otlp")[0].status is Status.ERROR


@pytest.mark.parametrize("content", ["[]", "[1, 2]\n", "42"])
def test_otlp_rejects_non_object_documents(tmp_path: Path, content: str) -> None:
    path = tmp_path / "t.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(IngestError, match="expected an OTLP JSON object"):
        load(path, "otlp")


def test_otlp_rejects_out_of_range_timestamp(tmp_path: Path) -> None:
    doc = _span_doc().replace("1793696400000000000", "9" * 30)
    path = tmp_path / "t.json"
    path.write_text(doc, encoding="utf-8")
    with pytest.raises(IngestError):
        load(path, "otlp")


def test_timestamps_are_normalised_to_utc(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    path.write_text(
        '{"call_id":"a","session_id":"s","timestamp":"2026-11-03T23:30:00-05:00","tool":"x"}\n',
        encoding="utf-8",
    )
    assert load(path, "jsonl")[0].timestamp.isoformat() == "2026-11-04T04:30:00+00:00"
