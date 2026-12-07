"""Helpers to inspect tool-call arguments: flatten, find URLs, match hosts."""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Iterable, Iterator, Mapping
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import urlsplit

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_URL_HOST_RE = re.compile(r"^https?://(?:[^@/?#]*@)?([^/:?#\[\]]+)", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}'\""
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def flatten(arguments: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested arguments to ``{"a.b.0": "value"}`` with string values."""
    out: dict[str, str] = {}
    for key, value in arguments.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, f"{path}."))
        elif isinstance(value, list):
            out.update(flatten({str(i): v for i, v in enumerate(value)}, f"{path}."))
        elif isinstance(value, str):
            out[path] = value
        else:
            out[path] = json.dumps(value)
    return out


def iter_strings(arguments: Mapping[str, Any]) -> Iterator[str]:
    yield from flatten(arguments).values()


def _strip_trailing_punct(url: str) -> str:
    """Drop punctuation that ends a sentence, but keep the "]" of an IPv6 host."""
    while url and url[-1] in _TRAILING_PUNCT:
        if url[-1] == "]" and url.count("[") >= url.count("]"):
            break
        url = url[:-1]
    return url


def extract_hosts(arguments: Mapping[str, Any]) -> list[str]:
    """Lower-cased hosts of every http(s) URL found in the argument values, in order."""
    hosts: list[str] = []
    for text in iter_strings(arguments):
        for url in _URL_RE.findall(text):
            url = _strip_trailing_punct(url)  # prose: "see https://x.com, then"
            try:
                host = urlsplit(url).hostname
            except ValueError:  # malformed: fall back to the text after the scheme
                match = _URL_HOST_RE.match(url)
                host = match.group(1).lower() if match else None
            if host and host not in hosts:
                hosts.append(host)
    return hosts


def host_matches(host: str, domains: Iterable[str]) -> bool:
    """True if ``host`` equals a domain, is a subdomain of it, or matches a glob."""
    host = host.lower().rstrip(".")
    for domain in domains:
        domain = domain.lower().strip().rstrip(".")
        if not domain:
            continue
        if any(ch in domain for ch in "*?["):
            if fnmatchcase(host, domain):
                return True
        elif host == domain or host.endswith("." + domain):
            return True
    return False


def is_internal_host(host: str, internal_domains: Iterable[str]) -> bool:
    """Loopback names, private/loopback/link-local IPs and configured domains are internal."""
    if host_matches(host, ("localhost",)):  # RFC 6761: localhost and *.localhost
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return host_matches(host, internal_domains)
    return ip.is_private or ip.is_loopback or ip.is_link_local


def normalize_words(text: str) -> str:
    """``"create_payment-Intent"`` -> ``" create payment intent "`` for whole-word search."""
    return f" {_NON_ALNUM.sub(' ', text.lower()).strip()} "
