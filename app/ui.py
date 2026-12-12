"""Streamlit chat demo for the HR policy assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hr_rag.config import API_URL, COMPANY_NAME
from hr_rag.runtime import get_agent, index_ready
from hr_rag.schemas import AskResponse

SAMPLE_QUESTIONS = [
    "How many paid vacation days do full-time employees get after three years?",
    "How many days a week can I work remotely?",
    "What is the home-office stipend?",
    "How much notice must a manager give when resigning?",
    "Does Northline reimburse private jet travel?",
    "What is the CEO's salary?",
]


def _api_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        detail = payload.get("detail", response.text)
        return str(detail)
    except Exception:
        return response.text or f"HTTP {response.status_code}"


def call_api(question: str) -> AskResponse:
    try:
        response = httpx.post(
            f"{API_URL}/ask",
            json={"question": question},
            timeout=120.0,
        )
    except httpx.RequestError:
        if index_ready():
            return get_agent().ask(question)
        raise RuntimeError(
            "API is unreachable and the handbook index is missing. "
            "Run python scripts/ingest.py after adding OPENAI_API_KEY."
        )
    if response.status_code >= 400:
        raise RuntimeError(_api_error_detail(response))
    return AskResponse.model_validate(response.json())


def api_health() -> dict | None:
    try:
        response = httpx.get(f"{API_URL}/health", timeout=3.0)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


st.set_page_config(page_title="Northline HR Policy Assistant", layout="wide")
st.title("Northline Labs HR Policy Assistant")
st.caption(
    f"{COMPANY_NAME} is a fictional company. Answers are grounded in the demo handbook "
    "and are not legal advice."
)

health = api_health()
if health and health.get("index_ready"):
    st.success("API connected · handbook index ready")
elif health:
    st.warning(
        "API connected, but the handbook index is missing. "
        "Run `python scripts/ingest.py` after adding OPENAI_API_KEY."
    )
elif index_ready():
    st.info("API is down. The UI will call the local agent directly.")
else:
    st.error("Index missing. Run `python scripts/ingest.py` after adding OPENAI_API_KEY.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Sample questions")
    for sample in SAMPLE_QUESTIONS:
        if st.button(sample, use_container_width=True):
            st.session_state.pending = sample
    st.markdown("---")
    st.markdown(
        "The assistant answers only from handbook passages, cites section ids, "
        "and abstains when evidence is missing."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        payload = message.get("payload")
        if payload:
            st.write(
                f"Status: `{payload['status']}` · reason: `{payload['reason']}` · "
                f"min support: `{payload['min_support']}`"
            )
            for cite in payload.get("citations", []):
                with st.expander(f"{cite['id']} · {cite['title']}"):
                    st.write(cite["excerpt"])
                    st.caption(f"Effective {cite['effective_date']}")

prompt = st.chat_input("Ask about PTO, remote work, benefits, expenses, or offboarding")
pending = st.session_state.pop("pending", None)
question = pending or prompt

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving handbook evidence..."):
            try:
                result = call_api(question)
                st.markdown(result.answer)
                st.write(
                    f"Status: `{result.status}` · reason: `{result.reason}` · "
                    f"min support: `{result.min_support}`"
                )
                for cite in result.citations:
                    with st.expander(f"{cite.id} · {cite.title}"):
                        st.write(cite.excerpt)
                        st.caption(f"Effective {cite.effective_date}")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "payload": result.model_dump(),
                    }
                )
            except Exception as exc:
                err = f"Could not answer: {exc}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
