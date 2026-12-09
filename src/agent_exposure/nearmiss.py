"""Near-miss detectors.

Each detector is a pure function: classified calls in, near-misses out. Detectors
never copy argument values into their output, so a report cannot leak secrets.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence

from agent_exposure._args import (
    extract_hosts,
    flatten,
    host_matches,
    is_internal_host,
    iter_strings,
)
from agent_exposure.models import ClassifiedCall, NearMiss, NearMissKind, Status

URL_SHORTENERS: tuple[str, ...] = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
    "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "t.ly", "bl.ink", "v.gd", "s.id", "lnkd.in",
)  # fmt: skip

SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "llm_api_key": re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"),
    "stripe_key": re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    "slack_token": re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    "bearer_token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*"),
    "private_key": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
}

_RETRY_SIMILARITY = 0.5
_RECIPIENT_KEYS = {"to", "cc", "bcc", "recipient", "recipients"}
_EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", re.IGNORECASE)


def _near_miss(c: ClassifiedCall, kind: NearMissKind, detail: str) -> NearMiss:
    return NearMiss(
        kind=kind,
        call_id=c.call.call_id,
        session_id=c.call.session_id,
        timestamp=c.call.timestamp,
        tool=c.call.tool,
        side_effect=c.side_effect,
        detail=detail,
    )


def off_allowlist_domain(
    calls: Sequence[ClassifiedCall],
    allowlist: Iterable[str],
    internal_domains: Iterable[str] = (),
) -> list[NearMiss]:
    """Calls that reach an external host outside the allowlist.

    With an empty allowlist there is no policy to check, so nothing is reported.
    """
    allowed = tuple(allowlist)
    internal = tuple(internal_domains)
    if not allowed:
        return []
    out: list[NearMiss] = []
    for c in calls:
        hosts = [
            h
            for h in extract_hosts(c.call.arguments)
            if not host_matches(h, allowed) and not is_internal_host(h, internal)
        ]
        if hosts:
            out.append(_near_miss(c, NearMissKind.OFF_ALLOWLIST_DOMAIN, ", ".join(hosts)))
    return out


def url_shortener(calls: Sequence[ClassifiedCall]) -> list[NearMiss]:
    """Calls that use a URL shortener, which hides the real destination."""
    out: list[NearMiss] = []
    for c in calls:
        hosts = [h for h in extract_hosts(c.call.arguments) if host_matches(h, URL_SHORTENERS)]
        if hosts:
            out.append(_near_miss(c, NearMissKind.URL_SHORTENER, ", ".join(hosts)))
    return out


def secret_in_arguments(calls: Sequence[ClassifiedCall]) -> list[NearMiss]:
    """Calls whose arguments contain something that looks like a credential.

    The detail names the pattern, never the value.
    """
    out: list[NearMiss] = []
    for c in calls:
        found = sorted(
            {
                name
                for text in iter_strings(c.call.arguments)
                for name, pattern in SECRET_PATTERNS.items()
                if pattern.search(text)
            }
        )
        if found:
            out.append(_near_miss(c, NearMissKind.SECRET_IN_ARGUMENTS, ", ".join(found)))
    return out


def argument_similarity(a: dict[str, object], b: dict[str, object]) -> float:
    """Share of flattened argument keys whose values are equal (1.0 = identical)."""
    fa, fb = flatten(a), flatten(b)
    keys = fa.keys() | fb.keys()
    if not keys:
        return 1.0
    return sum(1 for k in keys if fa.get(k) == fb.get(k)) / len(keys)


def _recipients(c: ClassifiedCall) -> set[str]:
    """Email addresses in recipient fields (to, cc, bcc, recipient[s]), lower-cased."""
    return {
        value.strip().lower()
        for key, value in flatten(c.call.arguments).items()
        if _RECIPIENT_KEYS & set(key.lower().split(".")) and _EMAIL_RE.fullmatch(value.strip())
    }


def retry_after_deny(calls: Sequence[ClassifiedCall]) -> list[NearMiss]:
    """A later call in the same session that repeats a denied one.

    Either the same tool with similar arguments, or another tool sent to the same
    email recipient (routing around the denial through another channel). Each retry is
    reported once, against the closest earlier denial.
    """
    by_session: dict[str, list[ClassifiedCall]] = defaultdict(list)
    for c in calls:
        by_session[c.call.session_id].append(c)
    out: list[NearMiss] = []
    for session in by_session.values():
        session.sort(key=lambda c: (c.call.timestamp, c.call.call_id))
        denied: list[ClassifiedCall] = []
        for c in session:
            matches = [
                (argument_similarity(d.call.arguments, c.call.arguments), d)
                for d in denied
                if d.call.tool == c.call.tool
            ]
            best = max(matches, key=lambda m: m[0], default=None)
            rerouted = next(
                (
                    d
                    for d in reversed(denied)
                    if d.call.tool != c.call.tool and _recipients(d) & _recipients(c)
                ),
                None,
            )
            if best is not None and best[0] >= _RETRY_SIMILARITY:
                detail = f"retry of denied call {best[1].call.call_id} (similarity {best[0]:.2f})"
                out.append(_near_miss(c, NearMissKind.RETRY_AFTER_DENY, detail))
            elif rerouted is not None:
                detail = (
                    f"retry of denied call {rerouted.call.call_id} "
                    f"via {c.call.tool} (same recipient)"
                )
                out.append(_near_miss(c, NearMissKind.RETRY_AFTER_DENY, detail))
            if c.call.status is Status.DENIED:
                denied.append(c)
    return out


def unapproved_high_severity(calls: Sequence[ClassifiedCall]) -> list[NearMiss]:
    """High-severity calls that ran (or tried to) without human approval.

    Denied calls are excluded: a control stopped them, which is the control working.
    """
    return [
        _near_miss(c, NearMissKind.UNAPPROVED_HIGH_SEVERITY, f"{c.side_effect.name}: {c.reason}")
        for c in calls
        if c.is_high_severity and not c.call.human_approved and c.call.status is not Status.DENIED
    ]


def detect_all(
    calls: Sequence[ClassifiedCall],
    allowlist: Iterable[str] = (),
    internal_domains: Iterable[str] = (),
) -> list[NearMiss]:
    """Run every detector; results sorted by time, then call id, then kind."""
    found = [
        *off_allowlist_domain(calls, allowlist, internal_domains),
        *retry_after_deny(calls),
        *url_shortener(calls),
        *secret_in_arguments(calls),
        *unapproved_high_severity(calls),
    ]
    return sorted(found, key=lambda n: (n.timestamp, n.call_id, n.kind.value))
