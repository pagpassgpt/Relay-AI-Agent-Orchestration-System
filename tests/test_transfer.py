import numpy as np
import pytest

from learn import simulate
from transfer import identify, prefix


@pytest.mark.parametrize("n", [1, 50, 500])
def test_history_only(n):
    y, s, x = simulate(n, 120)
    a, j, v = prefix((y, s, x), 101)
    changed = x.copy()
    changed[np.arange(4) != j[:, None]] = 3
    other = prefix((y[::-1], s, changed), 101)
    assert all(
        np.array_equal(left, right)
        for left, right in zip((a, j, v), other, strict=True)
    )
    h = np.full((2, 4, 4, 3), 0.1)
    h[1, a, j, v - 1] = 0.8
    assert identify(h, a, j, v) == 1


@pytest.mark.parametrize("shift", [0, 1, 2])
def test_original_generator(shift):
    edge = (np.arange(4) + 1 + shift) % 4
    for a, b in zip(
        simulate(500, 123, shift), simulate(500, 123, shift, edges=edge), strict=True
    ):
        assert np.array_equal(a, b)
