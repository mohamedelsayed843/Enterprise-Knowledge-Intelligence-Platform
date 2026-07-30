"""
Enterprise Knowledge Intelligence Platform - Streamlit Dashboard

Run locally:
    export HF_TOKEN=hf_xxx   (or set it in a .env / environment variable)
    streamlit run streamlit_app.py

Run from a Kaggle notebook: see the "Launch Streamlit Dashboard" cell in
enterprise_knowledge_platform.ipynb, which starts this script in the
background and exposes it through an ngrok tunnel.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import ekip_core as core

st.set_page_config(
    page_title="Enterprise Knowledge Intelligence Platform",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model and Mistral LLM (first run can take a few minutes)...")
def load_pipeline(load_llm: bool) -> core.RAGPipeline:
    # Token is resolved from HF_TOKEN env / Kaggle Secrets — never shown in the UI.
    return core.RAGPipeline(hf_token=None, load_llm=load_llm)


def sidebar_settings() -> bool:
    st.sidebar.title("⚙️ Settings")
    load_llm = st.sidebar.checkbox(
        "Load Mistral LLM (uncheck for retrieval-only / faster demo)", value=True
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Embedding model: **BAAI/bge-m3**  \n"
        "LLM: **mistralai/Mistral-7B-Instruct-v0.3**  \n"
        "Vector store: **FAISS**  \n"
        "Metadata store: **SQLite**"
    )
    return load_llm


def render_upload_tab(pipeline: core.RAGPipeline) -> None:
    st.subheader("📤 Upload Documents")
    st.write("Supported types: PDF, DOCX, XLSX, CSV, PNG, JPG, JPEG.")

    uploaded_files = st.file_uploader(
        "Drop one or more files here",
        type=["pdf", "docx", "xlsx", "csv", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Process Uploaded Files", type="primary"):
        progress = st.progress(0.0, text="Starting...")
        results = []
        for i, uf in enumerate(uploaded_files):
            progress.progress(i / len(uploaded_files), text=f"Processing {uf.name}...")
            suffix = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.getbuffer())
                tmp_path = tmp.name
            try:
                result = pipeline.ingest_file(tmp_path, original_name=uf.name)
            except Exception as exc:  # noqa: BLE001
                result = {"file_name": uf.name, "status": "error", "error": str(exc)}
            finally:
                os.unlink(tmp_path)
            results.append(result)
        progress.progress(1.0, text="Done")
        st.success(f"Processed {len(results)} file(s).")
        st.dataframe(pd.DataFrame(results), use_container_width=True)


def render_chat_tab(pipeline: core.RAGPipeline) -> None:
    st.subheader("💬 AI Chat")
    st.caption(
        "Ask in English or Arabic, e.g. *Which contracts contain penalty clauses?* "
        "or *اعرض العقود الخاصة بمشروع Alpha*"
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    question = st.text_input("Ask a question about your knowledge base", key="chat_input")
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=10, value=core.TOP_K_DEFAULT)

    if st.button("Ask", type="primary") and question.strip():
        with st.spinner("Retrieving relevant chunks and generating an answer..."):
            result = pipeline.ask(question, top_k=top_k)
        st.session_state.chat_history.append((question, result))

    for q, result in reversed(st.session_state.chat_history):
        with st.container(border=True):
            st.markdown(f"**Q: {q}**")
            st.markdown(result.answer)
            st.progress(result.confidence, text=f"Confidence: {result.confidence:.0%}")
            if result.sources:
                st.caption("Sources: " + ", ".join(result.sources))


def render_search_tab(pipeline: core.RAGPipeline) -> None:
    st.subheader("🔎 Search")
    mode = st.radio("Search by", ["File Name", "Keyword", "Semantic Search"], horizontal=True)
    query = st.text_input("Search query")

    if query:
        if mode == "File Name":
            df = pipeline.search_by_filename(query)
        elif mode == "Keyword":
            df = pipeline.search_by_keyword(query)
        else:
            df = pipeline.search_semantic(query)
        st.write(f"{len(df)} result(s)")
        st.dataframe(df, use_container_width=True)


def render_knowledge_base_tab(pipeline: core.RAGPipeline) -> None:
    st.subheader("🗂️ Knowledge Base")
    stats = pipeline.knowledge_base_stats()

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Total Files", stats["total_files"])
    with col2:
        by_type = stats["by_type"]
        if by_type:
            st.bar_chart(pd.Series(by_type, name="Files"))

    st.markdown("### Indexed Files")
    files_df = pipeline.list_files()
    st.dataframe(files_df, use_container_width=True)

    if not files_df.empty:
        to_delete = st.selectbox("Delete a file from the knowledge base", ["-"] + files_df["file_name"].tolist())
        if to_delete != "-" and st.button("Delete", type="secondary"):
            pipeline.delete_file(to_delete)
            st.success(f"Deleted {to_delete}. Refresh the tab to see updated stats.")
            st.rerun()


def main() -> None:
    st.title("📚 Enterprise Knowledge Intelligence Platform")
    st.caption("RAG-powered search and Q&A across PDFs, Word, Excel, CSV, and scanned images.")

    load_llm = sidebar_settings()

    try:
        pipeline = load_pipeline(load_llm)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()
        return

    tab_upload, tab_chat, tab_search, tab_kb = st.tabs(
        ["Upload", "AI Chat", "Search", "Knowledge Base"]
    )
    with tab_upload:
        render_upload_tab(pipeline)
    with tab_chat:
        render_chat_tab(pipeline)
    with tab_search:
        render_search_tab(pipeline)
    with tab_kb:
        render_knowledge_base_tab(pipeline)


if __name__ == "__main__":
    main()
