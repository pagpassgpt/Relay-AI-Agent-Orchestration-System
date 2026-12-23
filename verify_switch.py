"""Check scalar callbacks, restart behavior and batched predictions."""

import gzip
import json
from pathlib import Path

from app.router import Specialist
from app.shadow import Bank, Shadow
from averaging import evaluate
from learn import COST, ROLES
from online import compile_tables
from switching import generate, score


def main(joint=False):
    path = Path("results/full-bank.json.gz")
    bank = Bank(path, joint="results/joint.npy" if joint else None)
    raw = json.loads(gzip.decompress(path.read_bytes()))
    tables = compile_tables(bank.models)
    for kind in ("stable", "abrupt", "recurring", "contaminated", "fast"):
        data = generate(raw["edges"], kind, 4, 1000)
        _, s, x, _ = data
        streams = [Shadow(bank, str(i)) for i in range(4)]

        def check(t, idx, pred, cost, streams=streams, s=s, x=x):
            for i in range(4):
                if t % 113 == 0:
                    streams[i] = Shadow(
                        bank, str(i), json.loads(json.dumps(streams[i].checkpoint()))
                    )
                tools = [
                    Specialist(r, int(c), lambda out=int(v): out)
                    for r, c, v in zip(ROLES, COST, x[i, t], strict=True)
                ]
                res = streams[i].observe(t, int(s[i, t]), tools)
                assert (res["expert"], res["prediction"], 3 - res["remaining"]) == (
                    idx[i],
                    pred[i],
                    cost[i],
                )

        if joint:
            evaluate(
                data, compile_tables(bank.models + [raw["pooled"]]), bank.joint, check
            )
        else:
            score(data, tables, bank.likelihood, "switch", check)
        print(kind, "4000 comparisons passed")


if __name__ == "__main__":
    main()
    main(True)
