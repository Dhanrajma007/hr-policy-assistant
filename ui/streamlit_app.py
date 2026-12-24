"""Chat UI: streamlit run ui/streamlit_app.py (the API must be running)."""
import os
import uuid

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
# Policy questions can wait on Groq rate-limit retries, so allow a long response time.
CHAT_TIMEOUT_SECONDS = 180

st.set_page_config(page_title="HR Policy Assistant", page_icon="📘")


def api_get(path: str):
    try:
        response = requests.get(f"{API_URL}{path}", timeout=10)
        return response.json() if response.ok else None
    except requests.RequestException:
        return None


def ask(question: str) -> tuple[dict | None, str | None]:
    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={"question": question, "session_id": st.session_state.session_id},
            timeout=CHAT_TIMEOUT_SECONDS,
        )
    except requests.ConnectionError:
        return None, f"Can't reach the API at {API_URL}. Start it with `uvicorn app.main:app`."
    except requests.Timeout:
        return None, "The API took too long to answer. Please try again."
    if response.status_code == 422:
        return None, "Questions must be between 1 and 1000 characters."
    try:
        body = response.json()
    except ValueError:
        return None, f"The API returned an unexpected response (HTTP {response.status_code})."
    if not response.ok:
        reference = f" (reference: {body['request_id']})" if body.get("request_id") else ""
        return None, f"{body.get('detail', 'Request failed.')}{reference}"
    return body, None


def show_sources(reply: dict) -> None:
    if reply.get("domains"):
        st.caption("Answered by: " + ", ".join(reply["domains"]))
    if reply.get("citations"):
        with st.expander(f"Sources ({len(reply['citations'])})"):
            for citation in reply["citations"]:
                st.markdown(f"- {citation['file']}, page {citation['page']}")


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []

with st.sidebar:
    st.header("HR Policy Assistant")
    health = api_get("/health")
    if health is None:
        st.error("API offline")
    elif health["status"] == "ready":
        st.success("API ready")
    else:
        st.warning(f"API not ready: {health['index']}")
    documents = api_get("/documents") or []
    if documents:
        st.subheader("Indexed policies")
        for document in documents:
            st.markdown(f"- {document['file']}")
    if st.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()
    st.caption("Answers come only from the indexed policies. Values in [brackets] are "
               "placeholders in the policy templates.")

st.title("📘 HR Policy Assistant")
st.caption("Ask about governance, conduct, equal opportunity and harassment, leave and "
           "flexible work, travel and expenses, or compensation and payroll.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("reply"):
            show_sources(message["reply"])

if question := st.chat_input("Ask an HR policy question"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Checking the policies..."):
            reply, error = ask(question)
        if error:
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {error}"})
        else:
            st.markdown(reply["answer"])
            show_sources(reply)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply["answer"], "reply": reply})
