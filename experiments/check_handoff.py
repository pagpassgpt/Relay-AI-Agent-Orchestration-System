"""Offline smoke test, synthetic metrics and separate checkpoint connections."""

import tempfile
from pathlib import Path

import pyarrow as pa
from handoff import pq, run


def main():
    with tempfile.TemporaryDirectory() as d:
        db = str(Path(d) / "demo.sqlite")
        f = Path(d) / "demo.parquet"
        pq.write_table(
            pa.table(
                {
                    "time": range(720),
                    "api_cpu": [1] * 360 + [80] * 360,
                    "cache_cpu": [2] * 720,
                }
            ),
            f,
        )
        r = run(db, str(f), "ob", 360)
        assert r["pending"] and not r["authorized"]
        f.unlink()
        t = r["token"]
        out = run(db, token=t, decision="investigate")
        assert (
            not out["pending"]
            and not out["authorized"]
            and out["evidence"] == r["evidence"]
        )
        for token, answer in [
            (t, "acknowledge"),
            ("unknown", "investigate"),
            (t, "execute"),
        ]:
            try:
                run(db, token=token, decision=answer)
            except ValueError:
                continue
            raise AssertionError("unexpected acceptance")
        print(
            "PASS: pause, reconnect without source, identical evidence, replay rejection, unknown token, invalid action"
        )


if __name__ == "__main__":
    main()
