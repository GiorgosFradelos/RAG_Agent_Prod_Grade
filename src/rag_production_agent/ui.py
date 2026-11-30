"""Streamlit frontend. It only talks to the API, never to Qdrant or Inngest directly."""

import hashlib
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def error_detail(response: requests.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


st.set_page_config(page_title="RAG over your PDFs", page_icon="📄", layout="centered")

# Streamlit re-runs this whole script on every click, and the uploaded file stays
# selected. Remember which files were sent so each one is ingested only once.
if "sent_files" not in st.session_state:
    st.session_state.sent_files = set()

# --- Upload -----------------------------------------------------------------------

st.title("Upload a PDF")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"])

if uploaded is not None:
    data = uploaded.getvalue()
    file_hash = hashlib.sha256(data).hexdigest()

    if file_hash in st.session_state.sent_files:
        st.info(f"Already ingested: {uploaded.name}")
    else:
        with st.spinner("Uploading..."):
            response = requests.post(f"{API_URL}/ingest", files={"file": (uploaded.name, data)}, timeout=60)
        if response.ok:
            st.session_state.sent_files.add(file_hash)
            st.success(f"Ingestion started for **{uploaded.name}**. Large files can take a few minutes.")
        else:
            st.error(f"Upload failed ({response.status_code}): {error_detail(response)}")

# --- Ask --------------------------------------------------------------------------

st.divider()
st.title("Ask a question about your PDFs")

with st.form("query"):
    question = st.text_input("Your question")
    top_k = st.number_input("Chunks to retrieve", min_value=1, max_value=20, value=5)
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching and generating..."):
        try:
            response = requests.post(
                f"{API_URL}/query", json={"question": question.strip(), "top_k": int(top_k)}, timeout=180
            )
        except requests.RequestException as e:
            st.error(f"Can't reach the API at {API_URL}: {e}")
            st.stop()

    if not response.ok:
        st.error(f"Query failed ({response.status_code}): {error_detail(response)}")
        st.stop()

    result = response.json()
    st.subheader("Answer")
    st.write(result["answer"])
    if result["sources"]:
        st.caption("Sources")
        for source in result["sources"]:
            st.write(f"- {source}")
