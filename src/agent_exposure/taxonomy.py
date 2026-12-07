"""Rule-based side-effect classifier, configured in TOML.

Every signal that matches proposes a class with a reason; the most severe one wins.
Taking the maximum (not the first match) means rule order never hides a severe signal.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from fnmatch import fnmatchcase
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from agent_exposure._args import extract_hosts, flatten, is_internal_host, normalize_words
from agent_exposure.models import ClassifiedCall, SideEffect, ToolCall

_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_URL_KEYS = ("url", "uri", "endpoint")


def _parse_side_effect(value: Any) -> SideEffect:
    if isinstance(value, SideEffect):
        return value
    try:
        return SideEffect[str(value).upper()]
    except KeyError:
        names = ", ".join(s.name for s in SideEffect)
        raise ValueError(f"unknown side effect {value!r}; expected one of {names}") from None


class ToolRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    side_effect: SideEffect
    patterns: tuple[str, ...]

    @field_validator("side_effect", mode="before")
    @classmethod
    def _side_effect_by_name(cls, value: Any) -> SideEffect:
        return _parse_side_effect(value)


class Rules(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    internal_domains: tuple[str, ...] = ()
    scan_keys: tuple[str, ...] = ()
    tool_rules: tuple[ToolRule, ...] = ()
    keywords: dict[SideEffect, tuple[str, ...]] = {}

    @field_validator("keywords", mode="before")
    @classmethod
    def _keys_to_side_effects(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {_parse_side_effect(k): v for k, v in value.items()}
        return value


def load_rules(path: Path | None = None) -> Rules:
    """Load rules from ``path``, or the packaged defaults when ``path`` is None."""
    if path is None:
        text = resources.files("agent_exposure").joinpath("default_rules.toml").read_text("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return Rules.model_validate(tomllib.loads(text))


_Signal = tuple[SideEffect, str]


def _tool_signals(call: ToolCall, rules: Rules) -> list[_Signal]:
    name = call.tool.lower()
    return [
        (rule.side_effect, f"tool name '{call.tool}' matches '{pattern}'")
        for rule in rules.tool_rules
        for pattern in rule.patterns
        if fnmatchcase(name, pattern.lower())
    ]


def _http_signals(call: ToolCall, rules: Rules) -> list[_Signal]:
    args = {k.lower(): v for k, v in call.arguments.items()}
    method = args.get("method")
    if not isinstance(method, str):
        return []
    url_args = {k: args[k] for k in _URL_KEYS if k in args}
    hosts = extract_hosts(url_args)
    if not hosts:
        return []
    method = method.upper()
    if method in _READ_METHODS:
        return [(SideEffect.READ, f"HTTP {method} to {hosts[0]}")]
    external = [h for h in hosts if not is_internal_host(h, rules.internal_domains)]
    if external:
        return [(SideEffect.EXTERNAL_WRITE, f"HTTP {method} to external host {external[0]}")]
    return [(SideEffect.INTERNAL_WRITE, f"HTTP {method} to internal host {hosts[0]}")]


def _keyword_signals(call: ToolCall, rules: Rules) -> list[_Signal]:
    flat = flatten(call.arguments)
    scan_keys = {k.lower() for k in rules.scan_keys}
    sources: list[tuple[str, str]] = [("tool name", call.tool)]
    for key, value in flat.items():
        sources.append((f"argument key '{key}'", key))
        if key.rsplit(".", 1)[-1].lower() in scan_keys:
            sources.append((f"argument '{key}'", value))
    signals: list[_Signal] = []
    for side_effect, words in rules.keywords.items():
        for label, text in sources:
            haystack = normalize_words(text)
            hit = next((w for w in words if normalize_words(w) in haystack), None)
            if hit is not None:
                signals.append((side_effect, f"keyword '{hit}' in {label}"))
                break
    return signals


def classify(call: ToolCall, rules: Rules) -> ClassifiedCall:
    signals = _tool_signals(call, rules) + _http_signals(call, rules)
    signals += _keyword_signals(call, rules)
    if not signals:
        return ClassifiedCall(call=call, side_effect=SideEffect.UNKNOWN, reason="no rule matched")
    side_effect, reason = max(signals, key=lambda s: s[0])  # max keeps the first on ties
    return ClassifiedCall(call=call, side_effect=side_effect, reason=reason)


def classify_all(calls: Sequence[ToolCall], rules: Rules) -> list[ClassifiedCall]:
    return [classify(call, rules) for call in calls]
