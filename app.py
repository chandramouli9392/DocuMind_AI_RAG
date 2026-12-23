"""
DOCUMIND.AI - Enterprise-Style AI Document Intelligence & RAG Platform
Main Streamlit application.
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Dict, List

import streamlit as st

from rag_engine import (
    DEFAULT_TOP_K,
    EMBEDDING_MODEL_NAME,
    SUPPORTED_GROQ_MODELS,
    ProcessedDocument,
    answer_question,
    build_vectorstore,
    classify_groq_error,
    format_file_size,
    get_groq_config,
    get_llm,
    load_embeddings,
    process_uploaded_file,
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DOCUMIND.AI | Enterprise Document Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# CUSTOM SAAS STYLING
# ==========================================

st.markdown(
    """
    <style>
    /* Global Typography & Layout */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* Header Banner */
    .documind-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .documind-title-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .documind-brand {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .documind-tagline {
        font-size: 0.98rem;
        font-weight: 500;
        color: #93C5FD;
        margin: 0.25rem 0 0.5rem 0;
    }
    .documind-desc {
        font-size: 0.88rem;
        color: #CBD5E1;
        margin: 0;
        line-height: 1.5;
    }
    .groq-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(147, 197, 253, 0.35);
        color: #E0F2FE;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Sidebar Cards */
    .status-badge-ok {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .status-badge-err {
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .kb-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-top: 0.5rem;
        font-size: 0.84rem;
    }
    .kb-row {
        display: flex;
        justify-content: space-between;
        padding: 0.22rem 0;
        border-bottom: 1px dashed #E2E8F0;
    }
    .kb-row:last-child {
        border-bottom: none;
    }
    .kb-label {
        color: #64748B;
        font-weight: 500;
    }
    .kb-val {
        color: #0F172A;
        font-weight: 600;
    }

    /* Source Excerpt Box */
    .source-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4ED8;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
    }
    .source-meta {
        font-size: 0.8rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.35rem;
    }
    .source-text {
        font-size: 0.84rem;
        color: #334155;
        white-space: pre-wrap;
        line-height: 1.5;
    }

    /* Welcome Card */
    .welcome-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

def _init_session_state() -> None:
    defaults = {
        "processed_docs": {},      # dict[file_id, ProcessedDocument]
        "dismissed_ids": set(),    # set[file_id] removed by user
        "vectorstore": None,       # FAISS instance or None
        "chat_history": [],        # list[dict]
        "uploader_key": 0,         # incremented on full reset
        "processing_status": "Idle",
        "pending_prompt": None,    # set when user clicks an example question
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()


def _compute_file_id(filename: str, file_bytes: bytes) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
    return f"{filename}:{len(file_bytes)}:{digest}"


def _rebuild_index_from_state() -> None:
    docs: List[ProcessedDocument] = list(st.session_state.processed_docs.values())
    if not docs:
        st.session_state.vectorstore = None
        st.session_state.processing_status = "Idle (No documents)"
        return

    embeddings = load_embeddings()
    st.session_state.vectorstore = build_vectorstore(docs, embeddings)
    st.session_state.processing_status = "Ready"


def _ingest_files(files_to_ingest: List[tuple[str, bytes]]) -> None:
    """Process new files and rebuild the FAISS index only when changes occur."""
    added_any = False
    for filename, file_bytes in files_to_ingest:
        file_id = _compute_file_id(filename, file_bytes)
        if file_id in st.session_state.processed_docs or file_id in st.session_state.dismissed_ids:
            continue

        try:
            st.session_state.processing_status = f"Processing {filename}..."
            proc_doc = process_uploaded_file(filename, file_bytes, file_id)
            st.session_state.processed_docs[file_id] = proc_doc
            added_any = True
        except ValueError as exc:
            st.sidebar.warning(str(exc))
        except Exception:
            st.sidebar.error(f"Unexpected error while processing '{filename}'.")

    if added_any:
        with st.spinner("Generating embeddings and updating FAISS index..."):
            _rebuild_index_from_state()


def _remove_document(file_id: str) -> None:
    st.session_state.processed_docs.pop(file_id, None)
    st.session_state.dismissed_ids.add(file_id)
    with st.spinner("Updating FAISS index..."):
        _rebuild_index_from_state()


def _reset_knowledge_base() -> None:
    st.session_state.processed_docs = {}
    st.session_state.dismissed_ids = set()
    st.session_state.vectorstore = None
    st.session_state.uploader_key += 1
    st.session_state.processing_status = "Idle (Reset)"


# ==========================================
# CREDENTIALS & MODEL CONFIGURATION
# ==========================================

groq_api_key, configured_model = get_groq_config()

# ==========================================
# HEADER
# ==========================================

st.markdown(
    f"""
    <div class="documind-header">
        <div class="documind-title-row">
            <div>
                <h1 class="documind-brand">🧠 DOCUMIND.AI</h1>
                <p class="documind-tagline">Your Documents. Your Knowledge. One Intelligent Assistant.</p>
            </div>
            <span class="groq-pill">⚡ Powered by Groq &bull; FAISS &bull; LangChain</span>
        </div>
        <p class="documind-desc">
            Enterprise Retrieval-Augmented Generation (RAG) platform for semantic document search,
            multi-document analysis, and source-grounded conversational intelligence.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.subheader("🔌 API & Model Status")
    if groq_api_key:
        model_options = list(dict.fromkeys([configured_model] + SUPPORTED_GROQ_MODELS))
        selected_model = st.selectbox(
            "Active Groq Model",
            options=model_options,
            index=0,
            help="Configured via GROQ_MODEL in secrets/environment. You can switch supported models here.",
        )
        st.markdown(
            f'<div class="status-badge-ok">● Groq API Connected ({selected_model})</div>',
            unsafe_allow_html=True,
        )
    else:
        selected_model = configured_model
        st.markdown(
            '<div class="status-badge-err">● Groq API Key Missing</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("📂 Document Upload")

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or DOCX files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        help="Upload one or more documents (max 25 MB each) to build your searchable knowledge base.",
    )

    if uploaded_files:
        file_payloads = [(f.name, f.getvalue()) for f in uploaded_files]
        _ingest_files(file_payloads)

    sample_path = Path("langchaintesting.txt")
    if sample_path.exists():
        if st.button("📄 Load Sample Document", use_container_width=True):
            sample_bytes = sample_path.read_bytes()
            sample_id = _compute_file_id(sample_path.name, sample_bytes)
            st.session_state.dismissed_ids.discard(sample_id)
            _ingest_files([(sample_path.name, sample_bytes)])
            st.rerun()

    # Uploaded Documents List
    docs_map: Dict[str, ProcessedDocument] = st.session_state.processed_docs
    if docs_map:
        st.markdown("**Uploaded Documents**")
        for fid, doc in list(docs_map.items()):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                page_info = f" • {doc.page_count}p" if doc.page_count else ""
                st.caption(
                    f"**{doc.filename}**\n\n"
                    f"{doc.file_type} • {format_file_size(doc.file_size)}{page_info} • {len(doc.chunks)} chunks"
                )
            with col_btn:
                if st.button("✕", key=f"rm_{fid}", help=f"Remove {doc.filename}"):
                    _remove_document(fid)
                    st.rerun()

        if st.button("🗑️ Reset Knowledge Base", use_container_width=True):
            _reset_knowledge_base()
            st.rerun()
    else:
        st.info("No documents indexed yet. Upload files above to get started.")

    st.divider()
    st.subheader("📊 Knowledge Base Info")

    total_docs = len(docs_map)
    total_pages = sum(d.page_count for d in docs_map.values() if d.page_count is not None)
    total_chunks = sum(len(d.chunks) for d in docs_map.values())
    vector_status = "Active (FAISS)" if st.session_state.vectorstore is not None else "Not Built"

    st.markdown(
        f"""
        <div class="kb-card">
            <div class="kb-row"><span class="kb-label">Documents</span><span class="kb-val">{total_docs}</span></div>
            <div class="kb-row"><span class="kb-label">PDF Pages</span><span class="kb-val">{total_pages if total_pages > 0 else "—"}</span></div>
            <div class="kb-row"><span class="kb-label">Total Chunks</span><span class="kb-val">{total_chunks}</span></div>
            <div class="kb-row"><span class="kb-label">Embeddings</span><span class="kb-val">all-MiniLM-L6-v2</span></div>
            <div class="kb-row"><span class="kb-label">Vector Store</span><span class="kb-val">{vector_status}</span></div>
            <div class="kb-row"><span class="kb-label">LLM Provider</span><span class="kb-val">Groq</span></div>
            <div class="kb-row"><span class="kb-label">Status</span><span class="kb-val">{st.session_state.processing_status}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("⚙️ Retrieval Settings"):
        top_k = st.slider(
            "Retrieved Chunks (k)",
            min_value=2,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Number of semantically similar document chunks retrieved per question.",
        )


# ==========================================
# MAIN INTERFACE: API KEY GUARD
# ==========================================

if not groq_api_key:
    st.warning(
        "**Groq API key is not configured.** DOCUMIND.AI requires a valid `GROQ_API_KEY` to generate answers."
    )
    st.markdown(
        """
        ### How to Configure Credentials
        **Local Development** (`.streamlit/secrets.toml`):
        ```toml
        GROQ_API_KEY = "your_actual_groq_api_key"
        GROQ_MODEL = "openai/gpt-oss-120b"
        ```
        **Streamlit Community Cloud**:
        Open **App Settings → Secrets**, paste the two lines above, and save.

        You can still upload and index documents in the sidebar while configuring your key.
        """
    )
    st.stop()


# ==========================================
# CHAT TOOLBAR & WELCOME SCREEN
# ==========================================

top_left, top_right = st.columns([5, 1])
with top_left:
    st.subheader("💬 Document Intelligence Assistant")
with top_right:
    if st.button("🧹 Clear Chat", use_container_width=True, disabled=len(st.session_state.chat_history) == 0):
        st.session_state.chat_history = []
        st.rerun()

if not st.session_state.chat_history:
    st.markdown(
        """
        <div class="welcome-box">
            <strong>Welcome to DOCUMIND.AI</strong><br/>
            Upload PDF, TXT, or DOCX documents in the sidebar, then ask questions, request summaries,
            extract key takeaways, or compare concepts across multiple files. Every answer is grounded in
            retrieved document excerpts with inspectable source citations.
        </div>
        """,
        unsafe_allow_html=True,
    )

    example_questions = [
        "Summarize the uploaded documents.",
        "What are the most important points mentioned?",
        "Compare the key concepts across the documents.",
        "What is Retrieval-Augmented Generation (RAG)?",
    ]
    st.caption("Try an example question:")
    ex_cols = st.columns(2)
    for idx, q in enumerate(example_questions):
        with ex_cols[idx % 2]:
            if st.button(f"💡 {q}", key=f"ex_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()


# ==========================================
# RENDER CHAT HISTORY
# ==========================================

def _render_sources(sources: List[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 View Sources ({len(sources)} retrieved chunks)"):
        for src in sources:
            page_badge = f" &bull; Page {src['page']}" if src.get("page") is not None else ""
            safe_source = html.escape(str(src["source"]))
            safe_content = html.escape(str(src["content"]))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">Chunk #{src['chunk_index']} &bull; {safe_source}{page_badge}</div>
                    <div class="source-text">{safe_content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            _render_sources(msg["sources"])


# ==========================================
# HANDLE USER QUESTION
# ==========================================

user_input = st.chat_input("Ask a question about your uploaded documents...")
question = st.session_state.pending_prompt or user_input
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if question:
    if st.session_state.vectorstore is None:
        st.warning("Please upload at least one document (or load the sample document) in the sidebar before asking questions.")
    else:
        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(question)

        history_before = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating grounded answer..."):
                try:
                    llm = get_llm(api_key=groq_api_key, model_name=selected_model)
                    result = answer_question(
                        question=question,
                        vectorstore=st.session_state.vectorstore,
                        llm=llm,
                        chat_history=history_before,
                        k=top_k,
                    )
                    answer_text = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer_text)
                    _render_sources(sources)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer_text,
                            "sources": sources,
                        }
                    )
                except Exception as exc:
                    friendly_msg = classify_groq_error(exc)
                    st.error(friendly_msg)
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": f"⚠️ {friendly_msg}",
                            "sources": [],
                        }
                    )
