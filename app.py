"""
DOCUMIND.AI - Enterprise-Style AI Document Intelligence & RAG Platform
Main Streamlit application with Retrieval-Only Mode, Optional Multi-Provider
External LLM support, Automatic Fallback, and Session Isolation.
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from rag_engine import (
    DEFAULT_MODELS,
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    PROVIDER_CUSTOM,
    PROVIDER_OPENAI,
    SUPPORTED_PROVIDERS,
    ProcessedDocument,
    ProviderConfig,
    answer_question,
    build_vectorstore,
    format_file_size,
    get_admin_provider_configs,
    load_embeddings,
    process_uploaded_file,
    validate_provider_connection,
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
    .arch-pill {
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

    /* Active Response Mode Badges */
    .mode-badge-blue {
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
        padding: 0.55rem 0.9rem;
        border-radius: 10px;
        font-size: 0.86rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .mode-badge-green {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 0.55rem 0.9rem;
        border-radius: 10px;
        font-size: 0.86rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .mode-badge-yellow {
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
        padding: 0.55rem 0.9rem;
        border-radius: 10px;
        font-size: 0.86rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }

    /* Sidebar Cards */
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
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SESSION STATE INITIALIZATION (ISOLATED PER VISITOR)
# ==========================================

def _init_session_state() -> None:
    defaults = {
        "processed_docs": {},            # dict[file_id, ProcessedDocument]
        "dismissed_ids": set(),          # set[file_id] removed by user
        "vectorstore": None,             # session-local FAISS instance or None
        "chat_history": [],              # session-local list[dict]
        "uploader_key": 0,               # incremented on full KB reset
        "processing_status": "Idle",
        "pending_prompt": None,          # set when user clicks an example question
        "visitor_provider_config": None, # session-only ProviderConfig or None
        "provider_feedback": None,       # tuple(ok: bool, msg: str) or None
        "last_response_mode": None,      # "llm" | "retrieval_only" | "fallback" | None
        "last_fallback_reason": None,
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
    """Process new files and rebuild this session's FAISS index only when changes occur."""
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


def _resolve_active_provider() -> Optional[ProviderConfig]:
    """
    Provider priority:
    1. Visitor-selected and validated provider (session state only)
    2. Administrator-configured provider (Streamlit Secrets / env)
    3. None -> Retrieval-Only Mode
    """
    if st.session_state.visitor_provider_config is not None:
        return st.session_state.visitor_provider_config

    admin_configs = get_admin_provider_configs()
    if admin_configs:
        return admin_configs[0]

    return None


# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
    <div class="documind-header">
        <div class="documind-title-row">
            <div>
                <h1 class="documind-brand">🧠 DOCUMIND.AI</h1>
                <p class="documind-tagline">Your Documents. Your Knowledge. One Intelligent Assistant.</p>
            </div>
            <span class="arch-pill">⚡ FAISS &bull; Sentence Transformers &bull; LangChain &bull; Optional Multi-LLM</span>
        </div>
        <p class="documind-desc">
            Enterprise Retrieval-Augmented Generation (RAG) platform for semantic document search,
            source-grounded answers in Retrieval-Only Mode, and optional external LLM synthesis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    # 1. Document Upload
    st.subheader("📂 1. Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or DOCX files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        help="Upload one or more documents (max 25 MB each) to build your private session knowledge base.",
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

    st.divider()

    # 2. Uploaded Documents
    st.subheader("📑 2. Uploaded Documents")
    docs_map: Dict[str, ProcessedDocument] = st.session_state.processed_docs
    if docs_map:
        for fid, doc in list(docs_map.items()):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                page_info = f" • {doc.page_count}p" if doc.page_count else ""
                st.caption(
                    f"**{doc.filename}**\n\n"
                    f"{doc.file_type} • {format_file_size(doc.file_size)}{page_info} • "
                    f"{doc.char_count:,} chars • {len(doc.chunks)} chunks"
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

    # 3. Knowledge Base Information
    st.subheader("📊 3. Knowledge Base Information")
    total_docs = len(docs_map)
    total_pages = sum(d.page_count for d in docs_map.values() if d.page_count is not None)
    total_chars = sum(d.char_count for d in docs_map.values())
    total_chunks = sum(len(d.chunks) for d in docs_map.values())
    vs_obj = st.session_state.vectorstore
    total_vectors = vs_obj.index.ntotal if vs_obj is not None else 0
    vector_status = f"Active ({total_vectors} vectors)" if vs_obj is not None else "Not Built"

    active_provider = _resolve_active_provider()
    llm_label = (
        f"{active_provider.provider} ({active_provider.source})"
        if active_provider
        else "Retrieval-Only"
    )

    st.markdown(
        f"""
        <div class="kb-card">
            <div class="kb-row"><span class="kb-label">Documents</span><span class="kb-val">{total_docs}</span></div>
            <div class="kb-row"><span class="kb-label">PDF Pages</span><span class="kb-val">{total_pages if total_pages > 0 else "—"}</span></div>
            <div class="kb-row"><span class="kb-label">Extracted Chars</span><span class="kb-val">{total_chars:,}</span></div>
            <div class="kb-row"><span class="kb-label">Total Chunks</span><span class="kb-val">{total_chunks}</span></div>
            <div class="kb-row"><span class="kb-label">Embeddings</span><span class="kb-val">all-MiniLM-L6-v2</span></div>
            <div class="kb-row"><span class="kb-label">Vector Store</span><span class="kb-val">{vector_status}</span></div>
            <div class="kb-row"><span class="kb-label">Answer Mode</span><span class="kb-val">{html.escape(llm_label)}</span></div>
            <div class="kb-row"><span class="kb-label">Status</span><span class="kb-val">{html.escape(st.session_state.processing_status)}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # 4. Retrieval Settings
    with st.expander("⚙️ 4. Retrieval Settings", expanded=False):
        top_k = st.slider(
            "Retrieved Chunks (k)",
            min_value=2,
            max_value=8,
            value=DEFAULT_TOP_K,
            help="Number of semantically similar document chunks retrieved per question.",
        )
        relevance_threshold = st.slider(
            "Minimum Relevance Threshold",
            min_value=0.0,
            max_value=0.8,
            value=DEFAULT_RELEVANCE_THRESHOLD,
            step=0.05,
            help="Chunks below this similarity score are filtered out to prevent irrelevant results.",
        )

    # 5. AI Model Configuration (Optional)
    with st.expander("🔌 5. AI MODEL CONFIGURATION (OPTIONAL)", expanded=False):
        st.caption(
            "Connect your preferred external AI provider to enable LLM-powered responses. "
            "You can also use DOCUMIND.AI without an external API through Retrieval-Only Mode."
        )
        st.caption(
            "🔒 Visitor-provided credentials are kept in your current session only and are never persisted."
        )

        admin_providers = get_admin_provider_configs()
        if admin_providers and st.session_state.visitor_provider_config is None:
            admin_summary = ", ".join(f"{c.provider} ({c.model})" for c in admin_providers)
            st.info(f"Administrator-configured provider active: **{admin_summary}**")

        selected_provider = st.selectbox(
            "Provider",
            options=SUPPORTED_PROVIDERS,
            key="cfg_provider_select",
        )
        api_key_input = st.text_input(
            "API Key",
            type="password",
            key="cfg_api_key_input",
            placeholder="Paste your API key (optional)",
        )
        model_input = st.text_input(
            "Model Name",
            value=DEFAULT_MODELS.get(selected_provider, ""),
            key=f"cfg_model_input_{selected_provider}",
        )

        base_url_input: Optional[str] = None
        if selected_provider in (PROVIDER_CUSTOM, PROVIDER_OPENAI):
            base_url_input = st.text_input(
                "API Base URL" + (" (Required)" if selected_provider == PROVIDER_CUSTOM else " (Optional)"),
                key=f"cfg_base_url_{selected_provider}",
                placeholder="https://api.example.com/v1",
            )

        col_conn, col_disc = st.columns(2)
        with col_conn:
            if st.button("Connect & Test", use_container_width=True):
                candidate = ProviderConfig(
                    provider=selected_provider,
                    api_key=api_key_input.strip(),
                    model=model_input.strip(),
                    base_url=(base_url_input.strip() if base_url_input else None),
                    source="visitor",
                )
                with st.spinner(f"Validating {selected_provider} connection..."):
                    ok, msg = validate_provider_connection(candidate)
                if ok:
                    st.session_state.visitor_provider_config = candidate
                    st.session_state.last_response_mode = "llm"
                    st.session_state.last_fallback_reason = None
                    st.session_state.provider_feedback = (True, msg)
                else:
                    st.session_state.provider_feedback = (False, msg)
                st.rerun()

        with col_disc:
            if st.button(
                "Disconnect",
                use_container_width=True,
                disabled=st.session_state.visitor_provider_config is None,
            ):
                st.session_state.visitor_provider_config = None
                st.session_state.last_response_mode = None
                st.session_state.last_fallback_reason = None
                st.session_state.provider_feedback = (True, "Disconnected visitor provider. Reverted to default mode.")
                st.rerun()

        if st.session_state.provider_feedback:
            fb_ok, fb_msg = st.session_state.provider_feedback
            if fb_ok:
                st.success(fb_msg)
            else:
                st.error(fb_msg)


# ==========================================
# MAIN INTERFACE: STATUS & ACTIVE RESPONSE MODE
# ==========================================

active_provider = _resolve_active_provider()

if st.session_state.last_response_mode == "fallback":
    reason_text = st.session_state.last_fallback_reason or "External provider request failed."
    st.markdown(
        f'<div class="mode-badge-yellow">🟡 External LLM Unavailable – Retrieval Fallback Active ({html.escape(reason_text)})</div>',
        unsafe_allow_html=True,
    )
elif active_provider is not None:
    st.markdown(
        f'<div class="mode-badge-green">🟢 RAG + LLM Active &bull; {html.escape(active_provider.provider)} ({html.escape(active_provider.model)})</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="mode-badge-blue">🔵 Retrieval-Only Mode &bull; No External API Key Required</div>',
        unsafe_allow_html=True,
    )
    st.info(
        "External LLM not configured. DOCUMIND.AI is running in Retrieval-Only Mode. "
        "You can still upload documents, search your knowledge base and ask questions."
    )


# ==========================================
# ALWAYS-ACTIVE DOCUMIND.AI CHAT PANEL
# ==========================================

top_left, top_right = st.columns([5, 1])
with top_left:
    st.subheader("💬 DOCUMIND.AI CHAT")
    st.caption("Ask anything about your uploaded documents.")
with top_right:
    if st.button("🧹 Clear Chat", use_container_width=True, disabled=len(st.session_state.chat_history) == 0):
        st.session_state.chat_history = []
        st.session_state.last_response_mode = None
        st.session_state.last_fallback_reason = None
        st.rerun()

if not st.session_state.chat_history:
    st.markdown(
        """
        <div class="welcome-box">
            <strong>Welcome to DOCUMIND.AI</strong><br/>
            Upload PDF, TXT, or DOCX documents in the sidebar, then ask questions below.
            DOCUMIND.AI always retrieves relevant passages using FAISS semantic search and displays
            verifiable document sources—with or without an external LLM.
        </div>
        """,
        unsafe_allow_html=True,
    )

    example_questions = [
        "Summarise this document.",
        "What are the key responsibilities?",
        "Explain the company's leave policy.",
        "What technologies are mentioned?",
        "Compare the information across uploaded documents.",
    ]
    st.caption("Try an example question:")
    ex_cols = st.columns(2)
    for idx, q in enumerate(example_questions):
        with ex_cols[idx % 2]:
            if st.button(f"💡 {q}", key=f"ex_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()


def _render_sources(sources: List[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 View Sources ({len(sources)} retrieved chunks)"):
        for src in sources:
            page_badge = f" &bull; Page {src['page']}" if src.get("page") is not None else ""
            score_val = src.get("score")
            score_badge = f" &bull; Relevance: {score_val:.0%}" if isinstance(score_val, (int, float)) else ""
            safe_source = html.escape(str(src["source"]))
            safe_content = html.escape(str(src["content"]))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">Chunk #{src['chunk_index']} &bull; {safe_source}{page_badge}{score_badge}</div>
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


# Always-visible chat input
user_input = st.chat_input("Ask a question about your documents...")
question = st.session_state.pending_prompt or user_input
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if question:
    if st.session_state.vectorstore is None:
        st.warning("Please upload at least one document (or load the sample document) in the sidebar before asking questions.")
    else:
        with st.chat_message("user"):
            st.markdown(question)

        history_before = list(st.session_state.chat_history)
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            spinner_label = (
                f"Searching documents and generating answer with {active_provider.provider}..."
                if active_provider
                else "Searching documents in Retrieval-Only Mode..."
            )
            with st.spinner(spinner_label):
                result = answer_question(
                    question=question,
                    vectorstore=st.session_state.vectorstore,
                    chat_history=history_before,
                    provider_config=active_provider,
                    k=top_k,
                    relevance_threshold=relevance_threshold,
                )

                answer_text = result["answer"]
                sources = result["sources"]
                st.session_state.last_response_mode = result["mode"]
                st.session_state.last_fallback_reason = result.get("fallback_reason")

                st.markdown(answer_text)
                _render_sources(sources)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                    }
                )
