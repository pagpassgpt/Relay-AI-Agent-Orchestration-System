"""Read-only research adapter. Never authorizes a production action."""

import gzip
import hashlib
import io
import json
import threading
from pathlib import Path

import numpy as np

from .router import investigate


class Bank:
    def __init__(self, path, *, joint=None):
        payload = Path(path).read_bytes()
        self.version = hashlib.sha256(payload).hexdigest()
        obj = json.loads(gzip.decompress(payload))
        self.models = obj["experts"]
        self.likelihood = np.asarray(obj["likelihood"], float)
        a = self.likelihood
        if (
            a.shape != (len(self.models), 4, 4, 3)
            or not len(self.models)
            or not np.all(np.isfinite(a) & (a > 0))
            or not np.allclose(a.sum((1, 3)), 1)
        ):
            raise ValueError("invalid model bank")
        self.symptom = a[:, :, 0].sum(2)
        if not np.allclose(a.sum(3), self.symptom[:, :, None]):
            raise ValueError("inconsistent marginals")
        self.joint = None
        if joint is not None:
            raw = Path(joint).read_bytes()
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
            if arr.shape != (1024, len(self.models)) or not np.all(
                np.isfinite(arr) & (arr > 0) & (arr <= 1)
            ):
                raise ValueError("invalid joint likelihood")
            masks = ((np.arange(1024)[:, None] // (4 ** np.arange(4))) % 4 > 0) @ (
                2 ** np.arange(4)
            )
            if not all(np.allclose(arr[masks == i].sum(0), 1) for i in range(16)):
                raise ValueError("unnormalized likelihood")
            self.joint = arr
            self.joint.flags.writeable = False
            self.version = hashlib.sha256(payload + raw).hexdigest()
            self.probs = np.array(
                [[row["posterior"] for row in m["states"]] for m in self.models]
            )
            self.symptom = arr[::256].T
        self.likelihood.flags.writeable = False
        self.symptom.flags.writeable = False


class Shadow:
    """One ordered, isolated incident stream. Use trusted checkpoints and read-only callbacks."""

    def __init__(self, bank, stream, checkpoint=None):
        if type(stream) is not str or not stream or len(stream) > 128:
            raise ValueError("invalid stream")
        self.stream = stream
        self.bank = bank
        self._lock = threading.Lock()
        self.mass = np.full(len(bank.models), 1 / len(bank.models))
        self.seq = 0
        if checkpoint is not None:
            if checkpoint["stream"] != stream or checkpoint["version"] != bank.version:
                raise ValueError("wrong checkpoint")
            p = np.array(checkpoint["weights"], dtype=float)
            if (
                p.shape != self.mass.shape
                or not np.isfinite(p).all()
                or (p < 0).any()
                or abs(p.sum() - 1) > 1e-9
            ):
                raise ValueError("invalid posterior")
            self.mass = p
            self.seq = checkpoint["sequence"]
            if type(self.seq) is not int or self.seq < 0:
                raise ValueError("invalid sequence")

    def checkpoint(self):
        with self._lock:
            return {
                "stream": self.stream,
                "version": self.bank.version,
                "weights": self.mass.tolist(),
                "sequence": self.seq,
            }

    def observe(self, sequence, symptom, tools):
        if type(symptom) is not int or not 0 <= symptom < 4:
            raise ValueError("invalid symptom")
        with self._lock:
            if type(sequence) is not int or sequence != self.seq:
                raise ValueError("duplicate or out of order")
            prior = self.mass * (1 - 1 / 300) + (1 / 300) / len(self.mass)
            updated = prior * self.bank.symptom[:, symptom]
            expert = int(updated.argmax())
            policy = self.bank.models[expert]
            result = investigate(policy, symptom, tools)
            if self.bank.joint is not None:
                key = symptom * 256 + sum(
                    e["value"] * 4 ** policy["roles"].index(e["role"])
                    for e in result["trace"]
                )
                updated = prior * self.bank.joint[key]
                p = (updated / updated.sum()) @ self.bank.probs[:, key, :]
                result.update(
                    prediction=int(p.argmax()),
                    confidence=float(p.max()),
                    review=bool(
                        p.max() < 0.9 or any(e["value"] == 3 for e in result["trace"])
                    ),
                )
            elif result["trace"]:
                first = result["trace"][0]
                j = policy["roles"].index(first["role"])
                updated = (
                    prior * self.bank.likelihood[:, symptom, j, first["value"] - 1]
                )
            self.mass = updated / updated.sum()
            self.seq += 1
            return {
                **result,
                "expert": expert,
                "sequence": sequence,
                "mode": "shadow",
                "authorized": False,
            }
