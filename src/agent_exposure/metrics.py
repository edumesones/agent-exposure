"""Exposure metrics, with exact Poisson (Garwood) confidence intervals."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date, timedelta

from pydantic import BaseModel, ConfigDict

from agent_exposure.models import ClassifiedCall, NearMiss, NearMissKind, SideEffect


class RateCI(BaseModel):
    """An event rate per ``per`` units of exposure, with a two-sided CI."""

    model_config = ConfigDict(frozen=True)

    events: int
    exposure: int
    per: int
    rate: float | None
    lower: float | None
    upper: float | None
    confidence: float


class ExposureMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    total_actions: int
    sessions: int
    actions_by_class: dict[str, int]
    high_severity_actions: int
    risky_actions_by_day: dict[date, int]
    risky_actions_per_day: float | None
    human_approval_ratio: float | None
    near_miss_actions: int
    near_misses_by_kind: dict[str, int]
    near_misses_per_1000: RateCI


def _poisson_cdf(k: int, mu: float) -> float:
    """P(X <= k) for X ~ Poisson(mu), summed in log space for stability."""
    if k < 0:
        return 0.0
    if mu == 0:
        return 1.0
    log_mu = math.log(mu)
    return min(1.0, sum(math.exp(i * log_mu - mu - math.lgamma(i + 1)) for i in range(k + 1)))


def _bisect(f: Callable[[float], float], lo: float, hi: float) -> float:
    """Root of a decreasing function ``f`` on [lo, hi]."""
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def poisson_ci(k: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) two-sided CI for a Poisson mean, given ``k`` observed events.

    lower solves P(X >= k | lower) = alpha/2; upper solves P(X <= k | upper) = alpha/2.
    Implemented by bisection on the Poisson CDF, so no scipy is needed.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    alpha = 1 - confidence
    hi = k + 20 + 10 * math.sqrt(k + 1)
    lower = 0.0 if k == 0 else _bisect(lambda mu: alpha / 2 - (1 - _poisson_cdf(k - 1, mu)), 0, k)
    upper = _bisect(lambda mu: _poisson_cdf(k, mu) - alpha / 2, k, hi)
    return lower, upper


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n or p == 0:
        return 1.0
    if p == 1:
        return 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n = math.lgamma(n + 1)
    return min(
        1.0,
        sum(
            math.exp(log_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p
                     + (n - i) * log_q)
            for i in range(k + 1)
        ),
    )  # fmt: skip


def binomial_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided CI for a proportion: ``k`` successes in ``n`` trials.

    lower solves P(X >= k | p) = alpha/2; upper solves P(X <= k | p) = alpha/2.
    """
    if not 0 <= k <= n or n == 0:
        raise ValueError("k and n must be 0 <= k <= n, n > 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    alpha = 1 - confidence
    lower = 0.0 if k == 0 else _bisect(lambda p: alpha / 2 - (1 - _binomial_cdf(k - 1, n, p)), 0, 1)
    upper = 1.0 if k == n else _bisect(lambda p: _binomial_cdf(k, n, p) - alpha / 2, 0, 1)
    return lower, upper


def rate_per(
    events: int, exposure: int, per: int = 1000, confidence: float = 0.95, *, bounded: bool = False
) -> RateCI:
    """Events per ``per`` units of exposure. Rate and CI are None when exposure is 0.

    With ``bounded=True`` each unit of exposure holds at most one event, so the upper
    bound is capped at ``per``. The Poisson interval can exceed it when exposure is tiny.
    """
    if exposure <= 0:
        return RateCI(
            events=events, exposure=exposure, per=per, rate=None, lower=None, upper=None,
            confidence=confidence,
        )  # fmt: skip
    lower, upper = poisson_ci(events, confidence)
    scale = per / exposure
    return RateCI(
        events=events, exposure=exposure, per=per, rate=events * scale, lower=lower * scale,
        upper=min(upper * scale, per) if bounded else upper * scale, confidence=confidence,
    )  # fmt: skip


def compute(calls: Sequence[ClassifiedCall], near_misses: Sequence[NearMiss]) -> ExposureMetrics:
    by_class = Counter(c.side_effect for c in calls)
    high = [c for c in calls if c.is_high_severity]
    by_day = Counter(c.call.timestamp.date() for c in high)

    risky_per_day: float | None = None
    if calls:
        first = min(c.call.timestamp for c in calls).date()
        last = max(c.call.timestamp for c in calls).date()
        days = (last - first).days + 1
        risky_per_day = len(high) / days
        by_day.update({first + timedelta(days=i): 0 for i in range(days)})

    # One action can trip several detectors. The rate counts actions with at least one
    # finding, so it stays between 0 and 1,000 per 1,000; findings are counted by kind.
    flagged = len({(n.session_id, n.call_id) for n in near_misses})
    by_kind = Counter(n.kind for n in near_misses)
    return ExposureMetrics(
        total_actions=len(calls),
        sessions=len({c.call.session_id for c in calls}),
        actions_by_class={s.name: by_class.get(s, 0) for s in SideEffect},
        high_severity_actions=len(high),
        risky_actions_by_day=dict(sorted(by_day.items())),
        risky_actions_per_day=risky_per_day,
        human_approval_ratio=(
            sum(c.call.human_approved for c in high) / len(high) if high else None
        ),
        near_miss_actions=flagged,
        near_misses_by_kind={k.value: by_kind.get(k, 0) for k in NearMissKind},
        near_misses_per_1000=rate_per(flagged, len(calls), bounded=True),
    )
