"""API tests with a fake llama.cpp backend (no model needed)."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
requests = pytest.importorskip("requests")

from fastapi.testclient import TestClient  # noqa: E402

from pio import api  # noqa: E402

TEXT = "Adults with type 2 diabetes received metformin or placebo. HbA1c fell more with metformin."


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("status %d" % self.status_code)


def fake_backend(monkeypatch, content, seen=None):
    def post(url, json=None, timeout=None):
        if seen is not None:
            seen.append((url, json))
        if url.endswith("/apply-template"):
            return FakeResp({"prompt": "<rendered>"})
        return FakeResp({"content": content})

    monkeypatch.setattr(api.requests, "post", post)


def test_valid_output(monkeypatch):
    out = json.dumps({"population": ["Adults with type 2 diabetes"], "intervention": ["metformin"],
                      "outcome": ["HbA1c fell"]})
    seen = []
    fake_backend(monkeypatch, out, seen)
    r = TestClient(api.app).post("/extract", json={"text": TEXT})
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True
    assert body["intervention"] == ["metformin"]
    assert body["ungrounded"] == [] and body["raw"] is None
    # the prompt sent for completion comes from the server's chat template, greedy decoding
    comp = [j for u, j in seen if u.endswith("/completion")][0]
    assert comp["prompt"] == "<rendered>" and comp["temperature"] == 0
    tmpl = [j for u, j in seen if u.endswith("/apply-template")][0]
    assert tmpl["messages"][0] == {"role": "system", "content": "/no_think"}
    assert TEXT in tmpl["messages"][1]["content"]


def test_ungrounded_spans_reported(monkeypatch):
    out = json.dumps({"population": ["children"], "intervention": ["metformin"], "outcome": []})
    fake_backend(monkeypatch, out)
    body = TestClient(api.app).post("/extract", json={"text": TEXT}).json()
    assert body["valid"] is True and body["ungrounded"] == ["children"]


def test_invalid_output_returns_raw(monkeypatch):
    fake_backend(monkeypatch, '{"population": ["x"], "intervention": [')   # cut off
    body = TestClient(api.app).post("/extract", json={"text": TEXT}).json()
    assert body["valid"] is False and body["raw"].startswith('{"population"')
    assert body["population"] == []


def test_input_validation():
    c = TestClient(api.app)
    assert c.post("/extract", json={"text": ""}).status_code == 422
    assert c.post("/extract", json={"text": "   "}).status_code == 422
    assert c.post("/extract", json={}).status_code == 422
    assert c.post("/extract", json={"text": "x" * (api.MAX_CHARS + 1)}).status_code == 422


def test_backend_down_gives_502(monkeypatch):
    def boom(url, json=None, timeout=None):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(api.requests, "post", boom)
    assert TestClient(api.app).post("/extract", json={"text": TEXT}).status_code == 502


def test_health(monkeypatch):
    monkeypatch.setattr(api.requests, "get", lambda url, timeout=None: FakeResp({}, 200))
    assert TestClient(api.app).get("/health").json()["status"] == "ok"

    def boom(url, timeout=None):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(api.requests, "get", boom)
    assert TestClient(api.app).get("/health").json()["status"] == "backend_unavailable"