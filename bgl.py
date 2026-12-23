"""Research-only Loghub BGL replay. No raw events are persisted."""

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log"
DIGEST = "2a819ea540909db682005c9cf948387a40729b5c2e9f19d430e29ce704825496"


def load(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("BGL sample changed")
    rows = sorted(
        [s.split(maxsplit=9) for s in raw.decode().splitlines()],
        key=lambda r: int(r[1]),
    )
    assert len(rows) == 2000 and all(len(r) == 10 for r in rows)
    assert all(rows[i - 1][1] < rows[i][1] for i in [1200, 1600])
    return (
        np.array([r[0] != "-" for r in rows], int),
        np.array([r[8] for r in rows]),
        np.array([re.sub(r"0x[0-9a-f]+|[0-9]+", " NUM ", r[9].lower()) for r in rows]),
    )


def score(y, p, calls):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p >= 0.5, average="binary", zero_division=0
    )
    return {
        "n": len(y),
        "alerts": int(y.sum()),
        "text_calls": int(calls.sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": np.mean((p - y) ** 2),
        "tn_fp_fn_tp": confusion_matrix(y, p >= 0.5, labels=[0, 1]).ravel().tolist(),
    }


def run(raw):
    y, level, msg = load(raw)
    train = slice(0, 1200)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(C=10, max_iter=500),
    )
    model.fit(msg[train], y[train])

    # Learn which severity buckets justify a second opinion on validation data.
    def base(k):
        a = y[train][level[train] == k]
        return (1 + a.sum()) / (2 + len(a))

    p = np.array([base(k) for k in level])
    valid = np.arange(1200, 1600)
    text = model.predict_proba(msg[valid])[:, 1]
    gain = {}
    for k in sorted(set(level[train])):
        mask = level[valid] == k
        gain[str(k)] = (
            float(np.mean(((p[valid] - y[valid]) ** 2 - (text - y[valid]) ** 2)[mask]))
            if mask.any()
            else 0
        )
    test = np.arange(1600, 2000)
    route = np.array([gain.get(str(k), 1) > 0.005 for k in level[test]])
    cascade = p[test].copy()
    if route.any():
        cascade[route] = model.predict_proba(msg[test][route])[:, 1]
    always = np.ones(400, bool)
    modes = {
        "fatal_rule": ((level[test] == "FATAL").astype(float), ~always),
        "severity": (p[test], ~always),
        "text": (model.predict_proba(msg[test])[:, 1], always),
        "cascade": (cascade, route),
    }
    novel = ~np.isin(msg[test], msg[:1600])
    disagree = (cascade >= 0.5) != (level[test] == "FATAL")
    return dict(
        source=URL,
        sha256=DIGEST,
        split=[1200, 400, 400],
        validation_brier_gain=gain,
        retrospective_disagreement={
            "reviews": int(disagree.sum()),
            "alerts_in_review": int(y[test][disagree].sum()),
            "unreviewed_errors": int(((cascade >= 0.5) != y[test])[~disagree].sum()),
        },
        **{
            name: {
                k: score(y[test][m], pred[m], calls[m])
                for k, (pred, calls) in modes.items()
            }
            for name, m in [("all", always), ("unseen_normalized_messages", novel)]
        },
    )


if __name__ == "__main__":
    raw = (
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urllib.request.urlopen(URL, timeout=30).read(2_000_000)
    )
    print(json.dumps(run(raw), indent=2))
