"""Release comparison with conservative, explicit decision thresholds."""

from math import sqrt


def interval(errors: int, count: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for one binomial proportion."""
    if not 0 <= errors <= count or count == 0:
        raise ValueError("Invalid binomial counts")
    z = 1.959963984540054
    p = errors / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return (
        0.0 if errors == 0 else max(0, center - half),
        1.0 if errors == count else min(1, center + half),
    )


def compare(i):
    n, e = i.canary_requests, i.canary_errors
    m, f = i.requests - n, i.errors - e
    c, s = e / n, f / m
    low, high = interval(e, n)
    left, right = interval(f, m)
    thin = min(n, m) < 100
    regression = not thin and low > right and 50 * (e * m - f * n) >= n * m
    return {
        "id": "R1",
        "thin": thin,
        "regression": regression,
        "canary_interval": [low, high],
        "stable_interval": [left, right],
        "gap_pp": round((c - s) * 100, 4),
        "text": f"Canary {e}/{n} ({c:.2%}) vs stable {f}/{m} ({s:.2%}). Gap {(c - s) * 100:+.2f} pp. "
        + (
            "Insufficient traffic."
            if thin
            else "Release discrepancy."
            if regression
            else "No release-specific trigger."
        ),
    }
