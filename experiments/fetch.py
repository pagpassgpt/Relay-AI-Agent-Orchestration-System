"""Download RCAEval metrics only. Run from the repository root."""

import hashlib
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main/"
INDEX = "ec0008c90d0c97076bc98370ac824c3c5a49be95d00bd6d6044ea8061861d271"


def cases(root):
    f = root / "cases.parquet"
    if hashlib.sha256(f.read_bytes()).hexdigest() != INDEX:
        raise ValueError("index changed")
    return pq.read_table(f).to_pylist()


def fetch(root):
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / "results" / "rca.json").read_text()
    )["sha256"]
    root.mkdir(exist_ok=True, parents=True)

    def get(case):
        name = "cases.parquet" if not case else case + "/metrics.parquet"
        f = root / (case + ".parquet" if case else name)
        expected = manifest[case] if case else INDEX
        if f.exists():
            if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
                raise ValueError("cached file changed: " + name)
            return True
        for i in range(3):
            try:
                with urllib.request.urlopen(BASE + name, timeout=35) as h:
                    data = h.read(32000000)
                if not data.startswith(b"PAR1") or not data.endswith(b"PAR1"):
                    raise ValueError("invalid parquet")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("upstream digest changed")
                tmp = f.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(f)
                return True
            except Exception as exc:
                if i == 2:
                    print(
                        case, type(exc).__name__, getattr(exc, "code", None), flush=True
                    )
                else:
                    time.sleep(1 + i)
        return False

    if not get(""):
        raise RuntimeError("missing index")
    ids = [r["case"] for r in cases(root)]
    random.Random(71).shuffle(ids)
    with ThreadPoolExecutor(10) as pool:
        count = sum(pool.map(get, ids))
        print("verified", count, len(ids))
        if count != len(ids):
            raise RuntimeError("incomplete download")


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
