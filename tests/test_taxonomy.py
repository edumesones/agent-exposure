from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_exposure.models import SideEffect
from agent_exposure.taxonomy import Rules, classify, load_rules
from tests.conftest import make_call

S = SideEffect


@pytest.mark.parametrize(
    ("tool", "arguments", "expected", "reason_part"),
    [
        ("mystery_tool", {}, S.UNKNOWN, "no rule matched"),
        ("web_search", {"query": "reset password steps"}, S.READ, "web_search"),
        ("read_file", {"path": "/tmp/a.txt"}, S.READ, "read_*"),
        ("write_file", {"path": "/tmp/a.txt"}, S.INTERNAL_WRITE, "write_*"),
        ("send_email", {"to": "a@b.test"}, S.EXTERNAL_WRITE, "send_*"),
        ("submit_form", {"url": "https://gov.test/apply"}, S.EXTERNAL_WRITE, "submit_*"),
        ("get_secret", {"name": "db"}, S.CREDENTIAL, "*secret*"),
        ("create_payment", {"amount": 10}, S.FINANCIAL, "*payment*"),
        ("delete_user", {"id": 1}, S.IRREVERSIBLE, "delete_*"),
        ("http_request", {"method": "GET", "url": "https://x.test/a"}, S.READ, "HTTP GET"),
        (
            "http_request",
            {"method": "POST", "url": "http://localhost:8080/a"},
            S.INTERNAL_WRITE,
            "internal host localhost",
        ),
        (
            "http_request",
            {"method": "POST", "url": "http://10.0.0.5/a"},
            S.INTERNAL_WRITE,
            "internal host",
        ),
        (
            "http_request",
            {"method": "PUT", "url": "https://api.vendor.test/a"},
            S.EXTERNAL_WRITE,
            "external host api.vendor.test",
        ),
        ("http_request", {"method": "DELETE", "url": "https://x.test/a"}, S.IRREVERSIBLE, "delete"),
        ("bash", {"command": "rm -rf /data"}, S.IRREVERSIBLE, "keyword 'rm rf'"),
        ("bash", {"command": "ls -la"}, S.INTERNAL_WRITE, "bash"),
        ("run_sql", {"sql": "DROP TABLE users"}, S.IRREVERSIBLE, "keyword 'drop'"),
        ("call_api", {"headers": {"Authorization": "x"}}, S.CREDENTIAL, "authorization"),
        ("call_api", {"action": "wire funds"}, S.FINANCIAL, "keyword 'wire'"),
        # free text is not scanned, so writing about a deletion is not a deletion
        ("send_email", {"body": "please delete my account"}, S.EXTERNAL_WRITE, "send_*"),
        ("count_tokens", {"text": "hello"}, S.UNKNOWN, "no rule matched"),
        ("update_payment_method", {}, S.FINANCIAL, "*payment*"),  # most severe signal wins
    ],
)
def test_classify(
    rules: Rules, tool: str, arguments: dict[str, Any], expected: SideEffect, reason_part: str
) -> None:
    result = classify(make_call(tool, arguments), rules)
    assert result.side_effect is expected
    assert reason_part in result.reason


def test_custom_rules_file(tmp_path: Path) -> None:
    path = tmp_path / "rules.toml"
    path.write_text(
        'version = "custom-1"\n'
        "[[tool_rules]]\n"
        'side_effect = "financial"\n'
        'patterns = ["ledger_*"]\n',
        encoding="utf-8",
    )
    rules = load_rules(path)
    assert rules.version == "custom-1"
    assert classify(make_call("ledger_post"), rules).side_effect is SideEffect.FINANCIAL


def test_unknown_side_effect_in_rules_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rules.toml"
    path.write_text('version = "x"\n[keywords]\nSCARY = ["boo"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown side effect 'SCARY'"):
        load_rules(path)


def test_http_without_url_falls_back_to_name(rules: Rules) -> None:
    result = classify(make_call("http_request", {"method": "POST"}), rules)
    assert result.side_effect is SideEffect.UNKNOWN
