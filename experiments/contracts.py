"""Metamorphic tests for the deployed research model, without external data."""

import numpy as np
import pyarrow as pa
from localize import localize
from rca import rank


def main():
    assert rank(np.ones(6), list("abcdef"), "c")["top3"] == 0.5
    assert rank(np.ones(6), list("abcdef"), "z")["top1"] == 0
    for seed in range(30):
        rng = np.random.default_rng(seed)
        a = rng.normal(10, 0.15, 720)
        a[360:] += 50
        b = rng.normal(15, 0.33, 720)
        clock = np.arange(720, dtype=np.int64)
        data = pa.table({"time": clock, "a_cpu": a, "b_cpu": b})
        fold = ("ob", "ss", "tt")[seed % 3]
        r = localize(data, 360, fold)
        assert r["review_required"]
        assert localize(data.select(["b_cpu", "time", "a_cpu"]), 360, fold) == r
        assert (
            localize(data.set_column(0, "time", pa.array(clock + 100)), 460, fold)[
                "ranking"
            ]
            == r["ranking"]
        )
        a[540:] = 1e9
        assert localize(data, 360, fold) == r
        assert localize(data, None, fold)["onset_source"] == "retrospective scan"
        assert localize(data.select(["time", "a_cpu"]), None, fold)["review_required"]
        for bad in [
            data.slice(1, 380),
            data.set_column(0, "time", pa.array(clock // 2)),
        ]:
            try:
                localize(bad, 360, fold)
            except ValueError:
                continue
            raise AssertionError("malformed clock accepted")
    print(
        "PASS: 30 seeded windows, timestamp and column invariance, future exclusion, automatic scan, review, malformed inputs and tie handling"
    )


if __name__ == "__main__":
    main()
