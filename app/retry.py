"""Bounded startup retry for brief Postgres unavailability."""

import time


def retry(operation, *, attempts=8, base=0.2, cap=2.0, sleeper=time.sleep):
    if attempts < 1:
        raise ValueError("attempts must be positive")
    last = None
    for index in range(attempts):
        try:
            return operation()
        except Exception as exc:
            last = exc
            if index == attempts - 1:
                break
            sleeper(min(cap, base * (2**index)))
    raise last
