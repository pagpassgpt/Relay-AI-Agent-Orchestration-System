"""Offline stream demo using the saved joint model and read-only callbacks."""

import json

from app.router import Specialist
from app.shadow import Bank, Shadow
from learn import COST, ROLES, simulate


def main():
    bank = Bank("results/full-bank.json.gz", joint="results/joint.npy")
    stream = Shadow(bank, "local-demo")
    checkpoints = []
    for segment in range(3):
        y, s, x = simulate(200, 4590 + segment, segment)
        correct = 0
        for j, (symptom, values) in enumerate(zip(s, x, strict=True)):
            probes = [
                Specialist(role, int(cost), lambda v=int(value): v)
                for role, cost, value in zip(ROLES, COST, values, strict=True)
            ]
            result = stream.observe(stream.seq, int(symptom), probes)
            correct += int(result["prediction"] == y[j])
            if j in (0, 49, 199):
                checkpoints.append(
                    {
                        "segment": segment,
                        "events": j + 1,
                        "correct_so_far": correct,
                        "last_observation": result,
                    }
                )
        stream = Shadow(bank, "local-demo", json.loads(json.dumps(stream.checkpoint())))
    print(json.dumps(checkpoints, indent=2))


if __name__ == "__main__":
    main()
