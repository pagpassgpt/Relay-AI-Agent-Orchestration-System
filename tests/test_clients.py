import anthropic
import httpx
import openai
import pytest

from app.domain import Plan
from app.models import Models


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_transport(provider, monkeypatch):
    for name in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(name + "_API_KEY", "test")
        monkeypatch.setenv(name + "_MODEL", "test-model")

    def handle(request):
        raw = '{"tasks":{"telemetry":"Check errors"},"unsure":false}'
        if provider == "openai":
            assert request.url.path == "/v1/chat/completions"
            data = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": raw},
                        "finish_reason": "stop",
                        "index": 0,
                    }
                ],
                "object": "chat.completion",
                "id": "test",
                "model": "test-model",
                "created": 123,
            }
        else:
            assert request.url.path == "/v1/messages"
            data = {
                "content": [{"type": "text", "text": raw}],
                "role": "assistant",
                "type": "message",
                "id": "test",
                "model": "test-model",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        return httpx.Response(200, json=data)

    models = Models()
    cls = openai.OpenAI if provider == "openai" else anthropic.Anthropic
    models.clients[provider] = cls(
        http_client=httpx.Client(transport=httpx.MockTransport(handle))
    )
    assert models.ask(provider, Plan, "Plan", {}).tasks == {"telemetry": "Check errors"}


@pytest.mark.parametrize("bad_id", [False, True])
def test_full_sdk_graph(monkeypatch, bad_id):
    import json

    from app.graph import build

    from .test_graph import BASE
    from .test_release import CASE

    for name in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(name + "_API_KEY", "test")
        monkeypatch.setenv(name + "_MODEL", "synthetic")
    models = Models()

    def handle(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][-1]["content"])
        if request.url.path == "/v1/messages":
            key = payload["fact"]["id"]
            content = {
                "fact_id": "X1" if bad_id and key == "R1" else key,
                "finding": {
                    "T1": "within_limits",
                    "H1": "no_match",
                    "R1": "release_review",
                    "C1": "timing_link",
                }[key],
                "unsure": False,
            }
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "model": "synthetic",
                    "role": "assistant",
                    "type": "message",
                    "usage": {"input_tokens": 11, "output_tokens": 3},
                    "content": [{"type": "text", "text": json.dumps(content)}],
                },
            )
        assert request.url.path == "/v1/chat/completions"
        if "results" in payload:
            assert all("usage" not in row for row in payload["results"])
            value = {
                "decision": "rollback_review",
                "citations": ["T1", "C1", "H1", "R1"],
                "unsure": False,
            }
        else:
            value = {"tasks": {"release": "Compare releases"}, "unsure": False}
        return httpx.Response(
            200,
            json={
                "id": "test",
                "model": "synthetic",
                "object": "chat.completion",
                "created": 1,
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 5,
                    "total_tokens": 30,
                },
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(value)},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    for provider, cls in [
        ("openai", openai.OpenAI),
        ("anthropic", anthropic.Anthropic),
    ]:
        models.clients[provider] = cls(
            http_client=httpx.Client(transport=httpx.MockTransport(handle))
        )
    report = build(models, lambda _: []).invoke({"incident": {**BASE, **CASE}})[
        "report"
    ]
    assert report["status"] == "review" and report["proposal"]
    assert len(report["reasons"]) == 1 + int(bad_id)
    assert len(report["usage"]) == 6
    assert sum(u["input_tokens"] for u in report["usage"].values()) == 94
    assert sum(u["output_tokens"] for u in report["usage"].values()) == 22
    assert "usage" not in report["proposal"]
