"""On-desk service ranking from supplied or simulated metric rows."""

from .telemetry import collect, simulate


def rank(service, metrics, incident):
    snapshot = collect(service, metrics, incident)
    rows = metrics or simulate(incident)
    scored = []
    for name, row in rows.items():
        score = (
            row.get("error_ppm", 0) * 3
            + row.get("latency_ms", 0) * 40
            + row.get("cpu_ppm", 0)
        )
        scored.append((score, name, row))
    scored.sort(key=lambda item: (-item[0], item[1]))
    ranking = [
        {
            "service": name,
            "score": score,
            "error_ppm": row.get("error_ppm", 0),
            "latency_ms": row.get("latency_ms", 0),
        }
        for score, name, row in scored
    ]
    lead = ranking[0]["service"] if ranking else service
    gap = (
        ranking[0]["score"] - ranking[1]["score"]
        if len(ranking) > 1
        else ranking[0]["score"]
    )
    return {
        "id": "A1",
        "ranking": ranking,
        "lead": lead,
        "margin": gap,
        "source": snapshot["source"],
        "text": (
            f"Leading candidate {lead} with margin {gap}. "
            "Ranking is advisory and cannot authorize a rollback."
        ),
    }
