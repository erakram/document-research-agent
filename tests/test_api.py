import json
from dataclasses import replace

import groq
import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent import AgentReply, Citation, DocumentResearchAgent
from app.main import RateLimiter, app
from app.store import DocumentStore
from tests.conftest import FakeEmbedder, FakeGroq, llm_message, tool_call


class StubAgent:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def ask(self, question, history, visitor=None, emit=None):
        self.visitor = visitor
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("SEED_SAMPLE_DOCS", "true")
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.01")  # ~10 KB, to test the size limit
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app.state.store = DocumentStore(tmp_path / "api.db", FakeEmbedder())  # skip the real model
    with TestClient(app) as c:
        yield c
    del app.state.store


def test_sample_documents_are_seeded(client):
    names = {d["name"] for d in client.get("/api/documents").json()}
    assert names == {"northwind-employee-handbook.md", "cloudvault-product-guide.md"}
    assert client.get("/api/health").json()["documents"] == 2


def test_upload_list_delete(client):
    res = client.post("/api/documents", files={"file": ("../../etc/notes.txt", b"Parking is free on Fridays.")})
    assert res.status_code == 201
    doc = res.json()
    assert doc["name"] == "notes.txt" and doc["chunks"] == 1  # path stripped from the name
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


@pytest.mark.parametrize("name, data, status", [
    ("malware.exe", b"MZ", 400),
    ("big.txt", b"x " * 10_000, 413),
])
def test_upload_rejects_bad_files(client, name, data, status):
    assert client.post("/api/documents", files={"file": (name, data)}).status_code == status


def test_ask_without_api_key_returns_503(client):
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 503


def test_ask_returns_answer_and_citations(client):
    client.app.state.agent = StubAgent(AgentReply(
        "Meals are covered up to USD 60 [S3].",
        [Citation("S3", "handbook.md", None, "Meals ... USD 60 per day.")],
        [{"name": "search_documents", "arguments": {"query": "meals"}}], 2))
    body = client.post("/api/ask", json={"question": "Meal allowance?"}).json()
    assert body["citations"][0] == {"source_id": "S3", "document": "handbook.md", "page": None,
                                    "text": "Meals ... USD 60 per day."}
    assert body["tool_calls"][0]["arguments"]["query"] == "meals"


def test_ask_with_no_documents(client):
    client.app.state.agent = StubAgent(AgentReply("unused"))
    for doc in client.get("/api/documents").json():
        client.app.state.store.delete_document(doc["id"])  # samples can only be removed directly
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 400


def test_ask_validates_input(client):
    client.app.state.agent = StubAgent(AgentReply("unused"))
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "q", "history": [{"role": "system", "content": "x"}]}).status_code == 422


def test_rate_limit_maps_to_429(client):
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    client.app.state.agent = StubAgent(error=groq.RateLimitError("slow down", response=response, body=None))
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 429


def visitor(client):
    """A second browser on the same app, with its own cookies."""
    other = TestClient(client.app)
    other.get("/")
    return other


def upload(client, name="notes.txt", text=b"Parking is free on Fridays."):
    return client.post("/api/documents", files={"file": (name, text)})


def test_visitor_cookie_is_private_and_stable(client):
    res = client.get("/api/documents")
    cookie = res.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert "set-cookie" not in client.get("/api/documents").headers  # reused, not replaced


def test_invalid_visitor_cookie_is_replaced(client):
    client.cookies.set("visitor_id", "short")
    res = client.get("/api/documents")
    assert "visitor_id=" in res.headers["set-cookie"]
    assert "visitor_id=short" not in res.headers["set-cookie"]


def test_visitors_cannot_list_each_others_uploads(client):
    other = visitor(client)
    upload(client, "mine.txt")
    assert "mine.txt" in {d["name"] for d in client.get("/api/documents").json()}
    assert "mine.txt" not in {d["name"] for d in other.get("/api/documents").json()}


def test_visitors_cannot_delete_each_others_uploads(client):
    other = visitor(client)
    doc = upload(client).json()
    assert other.delete(f"/api/documents/{doc['id']}").status_code == 404
    assert doc["id"] in {d["id"] for d in client.get("/api/documents").json()}


def test_samples_are_flagged_and_cannot_be_deleted(client):
    samples = client.get("/api/documents").json()
    assert all(d["sample"] for d in samples)
    for doc in samples:
        assert client.delete(f"/api/documents/{doc['id']}").status_code == 404
    assert len(client.get("/api/documents").json()) == 2
    assert upload(client).json()["sample"] is False


def test_ask_searches_as_the_current_visitor(client):
    agent = StubAgent(AgentReply("ok"))
    client.app.state.agent = agent
    client.post("/api/ask", json={"question": "hi"})
    assert agent.visitor == client.cookies["visitor_id"]


def test_health_does_not_count_uploads(client):
    upload(client)
    assert client.get("/api/health").json()["documents"] == 2


def test_document_limit_per_visitor(client):
    client.app.state.settings = replace(client.app.state.settings, max_docs_per_visitor=1)
    assert upload(client).status_code == 201
    assert upload(client).status_code == 409
    assert upload(visitor(client)).status_code == 201


def test_upload_rate_limit(client):
    client.app.state.upload_limiter = RateLimiter(per_key=1, total=10)
    assert upload(client).status_code == 201
    assert upload(client).status_code == 429
    assert upload(visitor(client)).status_code == 201


def test_question_rate_limit(client):
    client.app.state.agent = StubAgent(AgentReply("ok"))
    client.app.state.question_limiter = RateLimiter(per_key=1, total=10)
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 200
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 429


def test_total_limit_applies_across_visitors(client):
    client.app.state.agent = StubAgent(AgentReply("ok"))
    client.app.state.question_limiter = RateLimiter(per_key=5, total=1)
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 200
    assert visitor(client).post("/api/ask", json={"question": "hi"}).status_code == 429


def test_rate_limit_window_expires():
    limiter = RateLimiter(per_key=1, total=10, window=0)
    assert limiter.allow("a") and limiter.allow("a")


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_upload_stream_reports_each_stage(client):
    res = client.post("/api/documents/stream", files={"file": ("notes.txt", b"Parking is free on Fridays.")})
    assert res.headers["content-type"].startswith("application/x-ndjson")
    steps = events(res)
    assert [e["step"] for e in steps] == ["read", "chunk", "embed", "save", "done"]
    assert steps[0]["words"] == 5 and steps[1]["previews"][0]["text"] == "Parking is free on Fridays."
    assert steps[2]["dims"] == FakeEmbedder.dims
    assert steps[-1]["result"]["name"] == "notes.txt"


def test_upload_stream_errors(client):
    bad = events(client.post("/api/documents/stream", files={"file": ("malware.exe", b"MZ")}))
    assert bad[-1]["step"] == "error" and bad[-1]["status"] == 400
    # limits are checked before the stream starts, so they stay ordinary HTTP errors
    assert client.post("/api/documents/stream", files={"file": ("big.txt", b"x " * 10_000)}).status_code == 413


def test_ask_stream_shows_tool_calls_and_search(client):
    llm = FakeGroq([
        llm_message(tool_calls=[tool_call("c1", "search_documents", {"query": "meal allowance travel"})]),
        llm_message("Covered [S9999]."),
    ])
    client.app.state.agent = DocumentResearchAgent(llm, client.app.state.store, "test-model")
    steps = events(client.post("/api/ask/stream", json={"question": "Meals?"}))
    assert [e["step"] for e in steps] == ["think", "decision", "tool", "search", "think", "decision",
                                          "citations", "done"]
    search = steps[3]
    assert search["query"] == "meal allowance travel" and search["meaning"] and search["keyword"]
    assert search["results"][0]["keyword_rank"] >= 1
    assert steps[-2]["dropped"] == ["S9999"]
    assert steps[-1]["result"]["answer"] == "Covered [S9999]."


def test_ask_stream_errors(client):
    assert client.post("/api/ask/stream", json={"question": "hi"}).status_code == 503  # no API key
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    client.app.state.agent = StubAgent(error=groq.RateLimitError("slow down", response=response, body=None))
    last = events(client.post("/api/ask/stream", json={"question": "hi"}))[-1]
    assert last["step"] == "error" and last["status"] == 429
