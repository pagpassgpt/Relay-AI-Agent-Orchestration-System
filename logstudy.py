"""Retrospective validation-selected alert model. Preserve the prior test split."""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from bgl import URL, load


def run(raw):
    y, level, msg = load(raw)
    models = {}
    for name, options in [
        ("word", {"ngram_range": (1, 2)}),
        ("character", {"analyzer": "char_wb", "ngram_range": (3, 5)}),
    ]:
        for weight in [None, "balanced"]:
            key = f"{name}_{weight}"
            pipe = make_pipeline(
                TfidfVectorizer(min_df=2, **options),
                LogisticRegression(C=10, class_weight=weight, max_iter=500),
            )
            models[key] = pipe.fit(msg[:1200], y[:1200])

    def measure(yt, p, t):
        a = p >= t
        tp = int((a & (yt == 1)).sum())
        fp = int((a & (yt == 0)).sum())
        fn = int((~a & (yt == 1)).sum())
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "loss": 5 * fn + fp,
        }

    val = {}
    for key, pipe in models.items():
        p = pipe.predict_proba(msg[1200:1600])[:, 1]
        val[key] = min(
            [
                {"threshold": t, **measure(y[1200:1600], p, t)}
                for t in np.arange(1, 20) / 20
            ],
            key=lambda r: (r["loss"], abs(r["threshold"] - 0.5)),
        )
    winner = min(val, key=lambda k: val[k]["loss"])
    t = val[winner]["threshold"]
    pred = models[winner].predict_proba(msg[1600:])[:, 1]
    novel = ~np.isin(msg[1600:], msg[:1600])
    routed = level[1600:] != "INFO"
    filtered = np.zeros(400)
    filtered[routed] = models[winner].predict_proba(msg[1600:][routed])[:, 1]
    return {
        "validation": val,
        "chosen": winner,
        "test": measure(y[1600:], pred, t),
        "novel": measure(y[1600:][novel], pred[novel], t),
        "non_info_only": measure(y[1600:], filtered, t),
        "non_info_calls": int(routed.sum()),
    }


if __name__ == "__main__":
    raw = (
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urllib.request.urlopen(URL, timeout=30).read(2000000)
    )
    print(json.dumps(run(raw), indent=2))
