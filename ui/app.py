"""Streamlit chat UI for Grounded RAG.

Sidebar: upload PDFs, document status table, retrieval-mode toggle.
Main: chat where every answer shows numbered citations and an expandable
"Sources" panel with per-sentence verification badges.
"""
from __future__ import annotations

import json
import os
import re

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

MODE_LABELS = {
    "Hybrid + rerank (default)": "hybrid_rerank",
    "Hybrid (RRF fusion)": "hybrid",
    "Dense only": "dense",
    "BM25 only": "sparse",
}

STATUS_BADGE = {
    "supported": "🟢 supported",
    "weak": "🟠 weak",
    "uncited": "🔴 uncited",
    "invalid_citation": "🟣 invalid citation",
}


def api_get(path: str):
    return requests.get(f"{API_URL}{path}", timeout=10)


def fetch_documents() -> list[dict]:
    try:
        resp = api_get("/documents")
        resp.raise_for_status()
        return resp.json()
    except Exception:  # noqa: BLE001 - UI must stay alive when the API is down
        return []


def upload_document(name: str, data: bytes) -> bool:
    try:
        resp = requests.post(
            f"{API_URL}/documents",
            files={"file": (name, data, "application/pdf")},
            timeout=120,
        )
        resp.raise_for_status()
        return True
    except Exception:  # noqa: BLE001
        return False


def ask(question: str, mode: str) -> dict | None:
    """Stream tokens from /query/stream; return the final result payload."""
    final: dict | None = None
    try:
        with requests.post(
            f"{API_URL}/query/stream",
            json={"question": question, "mode": mode},
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line.removeprefix("data: ").strip()
                if payload == "[DONE]":
                    break
                event = json.loads(payload)
                if event.get("type") == "final":
                    final = event["result"]
    except Exception:  # noqa: BLE001
        return None
    return final


def with_superscripts(text: str) -> str:
    return re.sub(r"\[(\d+)\]", r"<sup>[\1]</sup>", text)


def render_sources(result: dict) -> None:
    with st.expander("Sources & citation checks", expanded=False):
        for cit in result.get("citations", []):
            st.markdown(
                f"**[{cit['index']}] {cit['doc_name']} — page {cit['page']}** "
                f"· {cit['section_path']} · score {cit['score']:.2f}"
            )
            st.caption(cit["snippet"])
        checks = result.get("checks") or []
        if checks:
            st.markdown("**Sentence checks**")
            for chk in checks:
                badge = STATUS_BADGE.get(chk["status"], chk["status"])
                st.markdown(f"- {badge} — {chk['text']}")
        lat = result.get("latency_ms") or {}
        if lat:
            summary = " · ".join(f"{k} {v:.0f} ms" for k, v in lat.items())
            st.caption(f"Latency: {summary}")


def main() -> None:
    st.set_page_config(page_title="Grounded RAG", layout="wide")
    st.title("📚 Grounded RAG")
    st.caption("Answers cite their sources — and every claim is verified against them.")

    with st.sidebar:
        st.header("Documents")
        uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
        if uploaded is not None and st.button("Index document"):
            if upload_document(uploaded.name, uploaded.read()):
                st.success(f"Indexing {uploaded.name} …refresh in a few seconds.")
                st.rerun()
            else:
                st.error("Upload failed — is the API running?")

        docs = fetch_documents()
        if docs:
            rows = [
                {
                    "file": d["filename"],
                    "status": d["status"],
                    "chunks": d.get("n_chunks", 0),
                }
                for d in docs
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.warning("No documents yet (or the API is unreachable).")

        st.divider()
        st.header("Retrieval mode")
        label = st.selectbox("Mode", list(MODE_LABELS), index=0)
        mode = MODE_LABELS[label]
        st.caption("Switch modes to feel the reranker's effect live.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(with_superscripts(msg["content"]), unsafe_allow_html=True)
            if msg.get("result"):
                render_sources(msg["result"])

    question = st.chat_input("Ask about your documents…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving, generating, verifying…"):
                result = ask(question, mode)
            if result is None:
                st.error("The API is unreachable or generation failed.")
                answer_text = "Sorry — I could not reach the API."
                result = None
            else:
                answer_text = result["answer"]
                st.markdown(with_superscripts(answer_text), unsafe_allow_html=True)
                if result.get("refused"):
                    st.info("Refused: no sufficiently relevant source was found.")
                render_sources(result)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer_text, "result": result}
        )


if __name__ == "__main__":
    main()
