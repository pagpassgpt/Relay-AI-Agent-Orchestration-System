"""Token and USD accounting from recorded provider usage."""

RATES = {
    "openai": {"input": 2.50 / 1_000_000, "output": 10.00 / 1_000_000},
    "anthropic": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "replay": {"input": 0.0, "output": 0.0},
    "rules": {"input": 0.0, "output": 0.0},
}


def summarize(usage, mode="rules"):
    rows = usage or {}
    inputs = sum(int(item.get("input_tokens") or 0) for item in rows.values())
    outputs = sum(int(item.get("output_tokens") or 0) for item in rows.values())
    usd = 0.0
    for item in rows.values():
        provider = item.get("provider") or mode
        rate = RATES.get(provider, RATES["replay"])
        usd += int(item.get("input_tokens") or 0) * rate["input"]
        usd += int(item.get("output_tokens") or 0) * rate["output"]
    return {
        "calls": len(rows),
        "input_tokens": inputs,
        "output_tokens": outputs,
        "usd": round(usd, 6),
        "mode": mode,
    }
