"""Retrospective batch guard, no ground-truth labels used at inference."""

import json
from pathlib import Path

import numpy as np

from learn import replay, simulate


def hist(data, model):
    _, s, x = data
    a = np.array([model["states"][256 * i]["actions"][3] for i in range(4)])
    assert (a >= 0).all()
    # Only the first acquired value and the observed symptom.
    code = s * 3 + x[np.arange(len(s)), a[s]] - 1
    return np.eye(12)[code].reshape(-1, 500, 12).mean(1)


def main():
    model = json.loads(Path("results/mixed.json").read_text())
    ref = np.array(
        [hist(simulate(20000, 3410 + i, i), model).mean(0) for i in range(2)]
    )

    def distance(h):
        return np.abs(h[:, None, :] - ref).sum(2).min(1) / 2

    calibration = np.concatenate(
        [distance(hist(simulate(50000, 3440 + i, i), model)) for i in range(2)]
    )
    limit = np.sort(calibration)[int(np.ceil(0.95 * (len(calibration) + 1))) - 1]
    out = {"threshold": limit, "batch": 500, "domains": {}}
    for i, key in enumerate(["iid", "known_shift", "reverse"]):
        data = simulate(50000, 3490 + i, i)
        p, _, _, missing = replay(model, data, "learned", 1)
        alarm = distance(hist(data, model)) > limit
        keep = (p.max(1) >= 0.8) & ~missing
        wrong = p.argmax(1) != data[0]
        out["domains"][key] = {
            "batches_flagged": int(alarm.sum()),
            "batches": len(alarm),
        }
        for mode, mask in [
            ("confidence", keep),
            ("guarded", keep & ~alarm.repeat(500)),
        ]:
            out["domains"][key][mode] = {
                "coverage": mask.mean(),
                "errors": int(wrong[mask].sum()),
                "risk": wrong[mask].mean() if mask.any() else None,
            }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
