"""Real Groq calls through the real index: pytest -m live"""
import pytest
from fastapi.testclient import TestClient

from app.config import DOCUMENTS, load_settings
from app.main import create_app

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def client():
    if not load_settings().secrets_file.is_file():
        pytest.skip("Secrets file not present")
    with TestClient(create_app()) as test_client:
        yield test_client


def ask(client, question, session_id=None):
    response = client.post("/chat", json={"question": question, "session_id": session_id})
    assert response.status_code == 200, response.text
    return response.json()


def test_leave_question_is_answered_with_citation(client):
    reply = ask(client, "How many paid sick days do employees get per year?")
    assert "leave" in reply["domains"]
    assert {"file": DOCUMENTS["leave"], "page": 2} in reply["citations"]


def test_unsupported_topic_gets_no_citations(client):
    reply = ask(client, "What is the policy on bringing pet dogs to the office?")
    assert reply["citations"] == []
