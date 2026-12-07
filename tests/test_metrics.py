from __future__ import annotations

from datetime import date

import pytest

from agent_exposure import metrics, nearmiss
from agent_exposure.models import SideEffect
from tests.conftest import classified

S = SideEffect


# Reference values: Garwood (1936) exact 95% limits, as tabulated e.g. in
# Ulm (1990) and reproduced by scipy.stats.chi2.ppf(0.025, 2k)/2, chi2.ppf(0.975, 2k+2)/2.
@pytest.mark.parametrize(
    ("k", "lower", "upper"),
    [
        (0, 0.0, 3.6889),
        (1, 0.0253, 5.5716),
        (2, 0.2422, 7.2247),
        (5, 1.6235, 11.6683),
        (10, 4.7954, 18.3904),
        (50, 37.1112, 65.9192),
    ],
)
def test_garwood_ci_matches_reference(k: int, lower: float, upper: float) -> None:
    lo, hi = metrics.poisson_ci(k)
    assert lo == pytest.approx(lower, abs=1e-3)
    assert hi == pytest.approx(upper, abs=1e-3)


def test_ci_other_confidence_is_narrower() -> None:
    lo90, hi90 = metrics.poisson_ci(5, 0.90)
    lo95, hi95 = metrics.poisson_ci(5, 0.95)
    assert lo95 < lo90 < 5 < hi90 < hi95


@pytest.mark.parametrize(("k", "conf"), [(-1, 0.95), (1, 0.0), (1, 1.0)])
def test_ci_rejects_bad_input(k: int, conf: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        metrics.poisson_ci(k, conf)


def test_rate_per_scales_and_bounds() -> None:
    r = metrics.rate_per(5, 1000)
    assert r.rate == 5.0
    assert r.lower == pytest.approx(1.6235, abs=1e-3)
    assert r.upper == pytest.approx(11.6683, abs=1e-3)
    assert metrics.rate_per(7, 10, bounded=True).upper == 1000
    assert metrics.rate_per(7, 10).upper is not None
    assert metrics.rate_per(7, 10).upper > 1000  # type: ignore[operator]
    empty = metrics.rate_per(0, 0)
    assert (empty.rate, empty.lower, empty.upper) == (None, None, None)


def test_compute() -> None:
    calls = [
        classified("read", side_effect=S.READ, minutes=0),
        classified("send", side_effect=S.EXTERNAL_WRITE, human_approved=True, minutes=1),
        classified("pay", {"url": "https://bit.ly/x"}, side_effect=S.FINANCIAL, minutes=60 * 48),
        classified("other", side_effect=S.READ, session_id="s2", minutes=60 * 48),
    ]
    found = nearmiss.detect_all(calls, ["example.com"])
    m = metrics.compute(calls, found)
    assert m.total_actions == 4
    assert m.sessions == 2
    assert m.actions_by_class["READ"] == 2
    assert m.actions_by_class["IRREVERSIBLE"] == 0
    assert m.high_severity_actions == 2
    assert m.risky_actions_by_day == {
        date(2026, 11, 3): 1, date(2026, 11, 4): 0, date(2026, 11, 5): 1,
    }  # fmt: skip
    assert m.risky_actions_per_day == pytest.approx(2 / 3)
    assert m.human_approval_ratio == 0.5
    # one call, three findings (off-allowlist, shortener, unapproved): one near-miss action
    assert m.near_miss_actions == 1
    assert sum(m.near_misses_by_kind.values()) == 3
    assert m.near_misses_per_1000.rate == 250.0


def test_compute_empty() -> None:
    m = metrics.compute([], [])
    assert m.total_actions == 0
    assert m.risky_actions_per_day is None
    assert m.human_approval_ratio is None
    assert m.near_misses_per_1000.rate is None
