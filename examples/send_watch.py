"""Send a JSONL rollout to the local desk. Reuse the same ID to retry safely."""

import argparse
import json
import os
import re
from urllib.request import Request, urlopen


def submit(watch, lines):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", watch):
        raise ValueError("Use a short alphanumeric rollout ID")
    for line in lines:
        if not line.strip():
            continue
        request = Request(
            f"http://127.0.0.1:8080/watches/{watch}/batches",
            data=line.encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["RELAY_TOKEN"],
            },
        )
        with urlopen(request, timeout=15) as response:
            state = json.load(response)
        print(len(state["trace"]), state["action"], state["runs"])
        if state["closed"]:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("watch")
    parser.add_argument("file", type=argparse.FileType("r"))
    args = parser.parse_args()
    submit(args.watch, args.file)
