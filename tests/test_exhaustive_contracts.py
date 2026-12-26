"""Exhaustive small-count oracle checks and boundary policy regressions."""

from math import comb, exp

import pytest

from app.cohorts import interval
from app.domain import Incident, observation, policy, telemetry
from app.sequential import ODDS, increment


@pytest.mark.parametrize(
    "n,m,k",
    [(n, m, k) for n in range(1, 13) for m in range(1, 13) for k in range(n + m + 1)],
)
def test_conditional_likelihood_oracle(n, m, k):
    support = range(max(0, k - m), min(n, k) + 1)
    weights = [comb(n, x) * comb(m, k - x) for x in support]
    for j, r in enumerate(ODDS):
        normalizer = sum(
            w * r**x for w, x in zip(weights, support, strict=False)
        ) / sum(weights)
        for x in support:
            assert exp(increment(n, m, x, k - x)[j]) == pytest.approx(
                r**x / normalizer, rel=1e-10
            )


@pytest.mark.parametrize("n,e", [(n, e) for n in range(1, 51) for e in range(n + 1)])
def test_wilson_symmetry(n, e):
    lo, hi = interval(e, n)
    other_lo, other_hi = interval(n - e, n)
    assert 0 <= lo <= hi <= 1
    assert lo - 1e-14 <= e / n <= hi + 1e-14
    if e == 0:
        assert lo == 0
    if e == n:
        assert hi == 1
    assert lo == pytest.approx(1 - other_hi, abs=1e-14)
    assert hi == pytest.approx(1 - other_lo, abs=1e-14)


@pytest.mark.parametrize("n", [0, 1, 99, 100, 101, 1000])
@pytest.mark.parametrize("latency", [None, 0, 749, 750, 751])
@pytest.mark.parametrize("rate", [0, 0.019, 0.02, 0.021, 1])
def test_policy_boundaries(n, latency, rate):
    e = int(n * rate)
    i = Incident(
        service="checkout",
        question="Check service",
        requests=n,
        errors=e,
        p95_ms=latency,
    )
    fact = telemetry(i)
    incomplete = n < 100 or latency is None
    breach = (n > 0 and 50 * e >= n) or (latency is not None and latency >= 750)
    assert fact["incomplete"] == incomplete
    assert fact["high"] == breach
    assert policy([fact])[0] == ("investigate" if incomplete or breach else "monitor")
    assert observation(fact) == (
        "incomplete" if incomplete else "breach" if breach else "within_limits"
    )
