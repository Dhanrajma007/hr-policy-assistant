import logging

import groq
import httpx
import pytest
from fastapi.testclient import TestClient

from app import store
from app.citations import Citation
from app.config import DOCUMENTS
from app.main import Services, create_app
from app.orchestrator import Reply
from app.secret_store import SecretsError
from conftest import FAKE_KEY, FakeEmbedder

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


class FakeAssistant:
    def __init__(self, error=None, complete=True):
        self.error = error
        self.complete = complete
        self.histories = []

    def ask(self, question, history):
        self.histories.append(history)
        if self.error:
            raise self.error
        return Reply(f"Answer {len(history)}", [Citation(DOCUMENTS["leave"], 2)], ["leave"],
                     complete=self.complete)


@pytest.fixture
def client_for(settings):
    settings.secrets_file.write_text(f"GROQ_API_KEY={FAKE_KEY}\n")
    clients = []

    def make(assistant=None, factory=None):
        if factory is None:
            def factory(config, key):
                assert key.get_secret_value() == FAKE_KEY
                return Services(assistant or FakeAssistant(), [{"domain": "leave"}])
        client = TestClient(create_app(settings, factory), raise_server_exceptions=False)
        clients.append(client.__enter__())
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def test_chat_returns_answer_and_keeps_session_history(client_for, settings):
    from app.ingest import ingest
    ingest(settings, FakeEmbedder)
    assistant = FakeAssistant()
    client = client_for(assistant)

    first = client.post("/chat", json={"question": "  Private question about my leave  "})
    session = first.json()["session_id"]
    for _ in range(4):
        last = client.post("/chat", json={"question": "Follow-up", "session_id": session})

    assert first.status_code == 200
    assert first.json()["citations"] == [{"file": DOCUMENTS["leave"], "page": 2}]
    assert first.headers["X-Request-ID"] == first.json()["request_id"]
    assert last.json()["answer"] == "Answer 6"
    assert assistant.histories[1] == [("user", "Private question about my leave"),
                                      ("assistant", "Answer 0")]
    assert client.get("/health").json()["status"] == "ready"
    assert client.get("/documents").json() == [{"domain": "leave"}]


@pytest.mark.parametrize("complete, calls", [(True, 1), (False, 2)])
def test_repeated_opening_question_is_served_from_cache(client_for, complete, calls):
    assistant = FakeAssistant(complete=complete)
    client = client_for(assistant)

    first = client.post("/chat", json={"question": "How much sick leave?"})
    second = client.post("/chat", json={"question": "  how much SICK leave  "})
    client.post("/chat", json={"question": "How much sick leave?",
                               "session_id": first.json()["session_id"]})

    assert second.json()["answer"] == first.json()["answer"]
    assert second.json()["citations"] == first.json()["citations"]
    assert len(assistant.histories) == calls + 1


def test_daily_limit_message_differs_from_minute_limit(client_for):
    from test_llm import rate_limit

    daily = client_for(FakeAssistant(rate_limit(daily=True))).post("/chat", json={"question": "a"})
    minute = client_for(FakeAssistant(rate_limit(daily=False))).post("/chat", json={"question": "b"})

    assert daily.status_code == minute.status_code == 429
    assert "daily" in daily.json()["detail"] and "minute" in minute.json()["detail"]


@pytest.mark.parametrize("body", [
    {"question": ""}, {"question": "   "}, {"question": "x" * 1001},
    {"question": "ok", "session_id": "not-a-uuid"}, {},
])
def test_invalid_input_is_rejected(client_for, body):
    assert client_for().post("/chat", json=body).status_code == 422


@pytest.mark.parametrize("error, status", [
    (groq.RateLimitError("limited", response=httpx.Response(429, request=REQUEST), body=None), 429),
    (groq.APITimeoutError(request=REQUEST), 504),
    (groq.AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None), 502),
    (RuntimeError("internal detail"), 500),
])
def test_llm_and_unexpected_errors_map_to_clean_responses(client_for, error, status):
    response = client_for(FakeAssistant(error)).post("/chat", json={"question": "hi"})

    assert response.status_code == status
    body = response.json()
    assert set(body) == {"detail", "request_id"}
    assert "internal detail" not in response.text and "Traceback" not in response.text


def test_missing_index_gives_503(client_for):
    def factory(config, key):
        raise store.IndexNotReadyError("No index found. Run: python -m app.ingest")

    client = client_for(factory=factory)
    assert client.post("/chat", json={"question": "hi"}).status_code == 503
    assert client.get("/documents").status_code == 503
    assert client.get("/health").json()["status"] == "not_ready"


@pytest.mark.parametrize("content, message", [
    (None, "Secrets file not found"),
    ("OTHER=1\n", "GROQ_API_KEY is missing"),
    ("GROQ_API_KEY=\n", "GROQ_API_KEY is missing"),
])
def test_startup_fails_without_key(settings, content, message):
    if content is not None:
        settings.secrets_file.write_text(content)
    with pytest.raises(SecretsError, match=message):
        with TestClient(create_app(settings, lambda c, k: None)):
            pass


def test_key_and_question_text_never_leak(client_for, settings, caplog):
    from app.ingest import ingest
    ingest(settings, FakeEmbedder)
    secret_question = "Confidential question about Priya"
    with caplog.at_level(logging.DEBUG):
        client = client_for()
        responses = [
            client.post("/chat", json={"question": secret_question}),
            client.get("/health"),
            client.get("/documents"),
        ]
        failing = client_for(FakeAssistant(RuntimeError(FAKE_KEY)))
        responses.append(failing.post("/chat", json={"question": secret_question}))

    log_file = (settings.log_dir / "app.log").read_text(encoding="utf-8")
    for text in [log_file, caplog.text, *(r.text for r in responses)]:
        assert FAKE_KEY not in text
    assert secret_question not in log_file
    for path in settings.data_dir.rglob("*.db"):
        assert FAKE_KEY.encode() not in path.read_bytes()
