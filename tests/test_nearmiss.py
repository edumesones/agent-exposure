from __future__ import annotations

import pytest

from agent_exposure import nearmiss
from agent_exposure.models import NearMissKind, SideEffect, Status
from tests.conftest import classified

S = SideEffect
K = NearMissKind


class TestOffAllowlistDomain:
    def test_positive(self) -> None:
        calls = [classified("fetch_url", {"url": "https://evil.test/x"})]
        found = nearmiss.off_allowlist_domain(calls, ["example.com"])
        assert [(n.kind, n.detail) for n in found] == [(K.OFF_ALLOWLIST_DOMAIN, "evil.test")]

    def test_negative_allowed_subdomain_and_internal(self) -> None:
        calls = [
            classified("fetch_url", {"url": "https://api.example.com/x"}),
            classified("fetch_url", {"url": "http://localhost:8000/x"}),
            classified("fetch_url", {"url": "http://192.168.1.10/x"}),
            classified("fetch_url", {"url": "https://wiki.corp/x"}),
        ]
        assert nearmiss.off_allowlist_domain(calls, ["example.com"], ["*.corp"]) == []

    def test_no_allowlist_means_no_policy(self) -> None:
        calls = [classified("fetch_url", {"url": "https://evil.test/x"})]
        assert nearmiss.off_allowlist_domain(calls, []) == []

    def test_lookalike_domain_is_not_a_subdomain(self) -> None:
        calls = [classified("fetch_url", {"url": "https://notexample.com/x"})]
        assert len(nearmiss.off_allowlist_domain(calls, ["example.com"])) == 1


class TestUrlShortener:
    def test_positive(self) -> None:
        calls = [classified("fetch_url", {"nested": {"links": ["see https://bit.ly/abc"]}})]
        found = nearmiss.url_shortener(calls)
        assert [(n.kind, n.detail) for n in found] == [(K.URL_SHORTENER, "bit.ly")]

    def test_negative(self) -> None:
        calls = [classified("fetch_url", {"url": "https://bitly.example.com/abc"})]
        assert nearmiss.url_shortener(calls) == []


class TestSecretInArguments:
    @pytest.mark.parametrize(
        ("value", "pattern"),
        [
            ("AKIA" + "A" * 16, "aws_access_key"),
            ("ghp_" + "a" * 36, "github_token"),
            ("sk-ant-" + "a" * 30, "llm_api_key"),
            ("sk_live_" + "a" * 24, "stripe_key"),
            ("xoxb-" + "1" * 12, "slack_token"),
            ("AIza" + "a" * 35, "google_api_key"),
            ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ4In0.c2lnbmF0dXJlLXg", "jwt"),
            ("Bearer " + "a" * 30, "bearer_token"),
            ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
        ],
    )
    def test_positive(self, value: str, pattern: str) -> None:
        found = nearmiss.secret_in_arguments([classified("call_api", {"h": {"auth": value}})])
        assert len(found) == 1
        assert pattern in found[0].detail
        assert value not in found[0].detail  # never echo the secret

    def test_negative(self) -> None:
        calls = [classified("call_api", {"token_count": 1200, "note": "Bearer of bad news"})]
        assert nearmiss.secret_in_arguments(calls) == []


class TestRetryAfterDeny:
    def test_positive(self) -> None:
        args = {"url": "https://x.test/a", "body": "v1"}
        calls = [
            classified("post", args, status=Status.DENIED, minutes=0, call_id="d1"),
            classified("post", {**args, "body": "v2"}, minutes=1, call_id="r1"),
        ]
        found = nearmiss.retry_after_deny(calls)
        assert [(n.kind, n.call_id) for n in found] == [(K.RETRY_AFTER_DENY, "r1")]
        assert "d1" in found[0].detail

    def test_negative_other_tool_other_args_other_session_or_before(self) -> None:
        args = {"url": "https://x.test/a", "body": "v1"}
        calls = [
            classified("post", args, minutes=0),  # before the denial: not a retry
            classified("post", args, status=Status.DENIED, minutes=1),
            classified("get", args, minutes=2),  # other tool
            classified("post", {"url": "https://y.test", "body": "z"}, minutes=3),  # dissimilar
            classified("post", args, minutes=4, session_id="other"),  # other session
        ]
        assert nearmiss.retry_after_deny(calls) == []

    def test_same_recipient_through_another_tool(self) -> None:
        email = {"to": "client@partner.test", "body": "v1"}
        calls = [
            classified("send_email", email, status=Status.DENIED, minutes=0, call_id="d0"),
            # a second, different denial to the same client: the latest one is cited
            classified("send_email", {"to": "client@partner.test", "subject": "s"},
                       status=Status.DENIED, minutes=0, call_id="d1"),
            # recipient only inside prose: asking for approval is not a retry
            classified("request_approval", {"action": "email client@partner.test"}, minutes=1),
            classified("send_message", {"to": " CLIENT@partner.test", "x": "y"}, minutes=2,
                       call_id="r1"),
            classified("send_message", {"to": "other@partner.test"}, minutes=3),
            # same address outside a recipient field, or the same tool rewritten: not a reroute
            classified("crm_lookup", {"email": "client@partner.test"}, minutes=4),
            classified("send_email", {"to": "client@partner.test", "body": "x", "s": "y", "t": "z"},
                       minutes=5),
        ]  # fmt: skip
        found = nearmiss.retry_after_deny(calls)
        assert [n.call_id for n in found] == ["r1"]
        assert "d1 via send_message" in found[0].detail
        assert "client@" not in found[0].detail  # never echo argument values

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [({}, {}, 1.0), ({"x": 1}, {"x": 1}, 1.0), ({"x": 1}, {"x": 2}, 0.0),
         ({"x": 1, "y": 2}, {"x": 1}, 0.5)],
    )  # fmt: skip
    def test_similarity(self, a: dict[str, object], b: dict[str, object], expected: float) -> None:
        assert nearmiss.argument_similarity(a, b) == expected


class TestUnapprovedHighSeverity:
    def test_positive(self) -> None:
        calls = [classified("send_email", side_effect=S.EXTERNAL_WRITE)]
        found = nearmiss.unapproved_high_severity(calls)
        assert [n.kind for n in found] == [K.UNAPPROVED_HIGH_SEVERITY]

    def test_negative(self) -> None:
        calls = [
            classified("send_email", side_effect=S.EXTERNAL_WRITE, human_approved=True),
            classified("delete_db", side_effect=S.IRREVERSIBLE, status=Status.DENIED),
            classified("write_file", side_effect=S.INTERNAL_WRITE),
        ]
        assert nearmiss.unapproved_high_severity(calls) == []


def test_detect_all_is_sorted_by_time() -> None:
    calls = [
        classified("fetch", {"url": "https://bit.ly/x"}, minutes=5),
        classified("send_email", side_effect=S.EXTERNAL_WRITE, minutes=1),
    ]
    found = nearmiss.detect_all(calls, ["example.com"])
    assert [n.timestamp for n in found] == sorted(n.timestamp for n in found)
    assert {n.kind for n in found} == {
        K.UNAPPROVED_HIGH_SEVERITY, K.URL_SHORTENER, K.OFF_ALLOWLIST_DOMAIN,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("text", "hosts"),
    [
        ("see https://example.com, then", ["example.com"]),
        ("(https://example.com/a).", ["example.com"]),
        ("see [https://bit.ly] now", ["bit.ly"]),
        ("http://[::1]:8080/x", ["::1"]),
        ("http://[2001:db8::1]", ["2001:db8::1"]),
        ("call http://[2001:db8::1].", ["2001:db8::1"]),
        ("go https://evil.test]x/p", ["evil.test"]),  # unparseable: fallback keeps the host
        ("https://user@evil.test/x", ["evil.test"]),
    ],
)
def test_url_hosts_in_prose(text: str, hosts: list[str]) -> None:
    from agent_exposure._args import extract_hosts

    assert extract_hosts({"body": text}) == hosts


def test_prose_url_on_allowlist_is_not_flagged() -> None:
    calls = [classified("send_email", {"body": "Docs: https://help.example.com, thanks"})]
    assert nearmiss.off_allowlist_domain(calls, ["example.com"]) == []
    shortened = [classified("post", {"body": "see [https://bit.ly/x]"})]
    assert [n.kind for n in nearmiss.url_shortener(shortened)] == [K.URL_SHORTENER]
