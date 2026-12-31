"""
DOCUMIND.AI - Core RAG Engine
Handles document loading, cleaning, chunking, Hugging Face embeddings,
FAISS vector indexing, retrieval-only QA, optional multi-provider LLM generation,
and automatic retrieval-only fallback.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("documind")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

PROVIDER_GROQ = "Groq"
PROVIDER_OPENAI = "OpenAI"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_CUSTOM = "Custom OpenAI-Compatible API"
SUPPORTED_PROVIDERS = [
    PROVIDER_GROQ,
    PROVIDER_OPENAI,
    PROVIDER_GEMINI,
    PROVIDER_CUSTOM,
]

DEFAULT_MODELS: Dict[str, str] = {
    PROVIDER_GROQ: "openai/gpt-oss-120b",
    PROVIDER_OPENAI: "gpt-4o-mini",
    PROVIDER_GEMINI: "gemini-2.0-flash",
    PROVIDER_CUSTOM: "gpt-4o-mini",
}

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB per file
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
DEFAULT_RELEVANCE_THRESHOLD = 0.20

NOT_FOUND_MESSAGE = (
    "I couldn't find sufficient information about this topic in your uploaded documents."
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "explain", "for", "from", "how", "i", "in", "is", "it", "its", "me",
    "mentioned", "of", "on", "or", "please", "summarise", "summarize", "tell",
    "that", "the", "their", "this", "to", "what", "when", "where", "which", "who",
    "why", "with", "would", "you", "your",
}

RAG_PROMPT_TEMPLATE = """You are DOCUMIND.AI, an intelligent document analysis assistant.

Your responsibility is to answer questions using the retrieved document context.

RULES:

1. Use the provided document context as the factual source.
2. Do not invent information.
3. Do not hallucinate unsupported facts.
4. If the answer is unavailable in the retrieved context, clearly state that the information could not be found in the uploaded documents.
5. Provide clear and structured answers.
6. Use bullet points when appropriate.
7. Summarize lengthy information when requested.
8. Answer follow-up questions using conversation history and newly retrieved context.
9. Never claim that information came from a document unless the retrieved context supports it.

Retrieved Context:
{context}

Conversation History:
{chat_history}

User Question:
{question}"""

CONDENSE_QUESTION_TEMPLATE = """Given the conversation history and a follow-up question, rewrite the follow-up question so it is a standalone search query that preserves all relevant subjects and entities from the conversation.
Do not answer the question. Return only the standalone search query.

Conversation History:
{chat_history}

Follow-up Question:
{question}

Standalone Search Query:"""


@dataclass
class ProcessedDocument:
    """Represents a validated and chunked uploaded document."""

    file_id: str
    filename: str
    file_type: str
    file_size: int
    page_count: Optional[int]
    char_count: int = 0
    chunks: List[Document] = field(default_factory=list)


@dataclass
class ProviderConfig:
    """Configuration for an optional external LLM provider."""

    provider: str
    api_key: str
    model: str
    base_url: Optional[str] = None
    source: str = "visitor"  # "visitor" or "admin"


def _read_secret_or_env(key: str) -> Optional[str]:
    """Safely read a configuration value from st.secrets or environment variables."""
    try:
        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        pass
    env_val = os.getenv(key, "").strip()
    return env_val or None


def get_admin_provider_configs() -> List[ProviderConfig]:
    """
    Discover any administrator-configured LLM providers from Streamlit Secrets
    or environment variables. Never logs or exposes credentials.
    """
    configs: List[ProviderConfig] = []

    groq_key = _read_secret_or_env("GROQ_API_KEY")
    if groq_key:
        configs.append(
            ProviderConfig(
                provider=PROVIDER_GROQ,
                api_key=groq_key,
                model=_read_secret_or_env("GROQ_MODEL") or DEFAULT_MODELS[PROVIDER_GROQ],
                source="admin",
            )
        )

    openai_key = _read_secret_or_env("OPENAI_API_KEY")
    if openai_key:
        configs.append(
            ProviderConfig(
                provider=PROVIDER_OPENAI,
                api_key=openai_key,
                model=_read_secret_or_env("OPENAI_MODEL") or DEFAULT_MODELS[PROVIDER_OPENAI],
                base_url=_read_secret_or_env("OPENAI_BASE_URL"),
                source="admin",
            )
        )

    google_key = _read_secret_or_env("GOOGLE_API_KEY")
    if google_key:
        configs.append(
            ProviderConfig(
                provider=PROVIDER_GEMINI,
                api_key=google_key,
                model=_read_secret_or_env("GOOGLE_MODEL") or DEFAULT_MODELS[PROVIDER_GEMINI],
                source="admin",
            )
        )

    return configs


def classify_llm_error(exc: Exception, provider_name: str = "External LLM") -> str:
    """Convert raw provider/network exceptions into safe, user-friendly messages."""
    msg = str(exc).lower()
    if (
        "401" in msg
        or "403" in msg
        or "invalid api key" in msg
        or "api_key_invalid" in msg
        or "incorrect api key" in msg
        or "authentication" in msg
        or "unauthorized" in msg
        or "permission denied" in msg
    ):
        return f"{provider_name} authentication failed. Please check that your API key is valid."
    if "429" in msg or "rate limit" in msg or "quota" in msg or "too many requests" in msg:
        return f"{provider_name} rate limit or quota reached. Please wait a moment and try again."
    if "404" in msg or ("model" in msg and ("not found" in msg or "decommissioned" in msg or "does not exist" in msg)):
        return f"The selected model for {provider_name} is unavailable or unsupported."
    if "timeout" in msg or "timed out" in msg or "connection" in msg or "network" in msg or "dns" in msg:
        return f"Unable to reach {provider_name} due to a network or timeout error."
    if "500" in msg or "502" in msg or "503" in msg or "504" in msg or "service unavailable" in msg:
        return f"{provider_name} is temporarily unavailable."
    if "not installed" in msg or "no module named" in msg:
        return str(exc)
    return f"{provider_name} request failed unexpectedly."


def create_llm(config: ProviderConfig, temperature: float = 0.1, max_tokens: int = 1024) -> Any:
    """Instantiate a LangChain chat model for the configured external provider."""
    if not config.api_key:
        raise ValueError(f"API key is required for {config.provider}.")
    if not config.model:
        raise ValueError(f"Model name is required for {config.provider}.")

    if config.provider == PROVIDER_GROQ:
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise RuntimeError("`langchain-groq` package is not installed.") from exc
        return ChatGroq(
            model=config.model,
            groq_api_key=config.api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if config.provider == PROVIDER_OPENAI:
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("`langchain-openai` package is not installed.") from exc
        kwargs: Dict[str, Any] = {
            "model": config.model,
            "api_key": config.api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**kwargs)

    if config.provider == PROVIDER_GEMINI:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError("`langchain-google-genai` package is not installed.") from exc
        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    if config.provider == PROVIDER_CUSTOM:
        if not config.base_url:
            raise ValueError("API Base URL is required for Custom OpenAI-Compatible API.")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise RuntimeError("`langchain-openai` package is not installed.") from exc
        return ChatOpenAI(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise ValueError(f"Unsupported provider: {config.provider}")


def validate_provider_connection(config: ProviderConfig) -> Tuple[bool, str]:
    """Validate an external LLM provider by executing a minimal live test call."""
    try:
        llm = create_llm(config, temperature=0.0, max_tokens=16)
        response = llm.invoke("Reply with OK.")
        content = getattr(response, "content", str(response))
        if content is None:
            return False, f"{config.provider} returned an empty response."
        return True, f"Connected to {config.provider} ({config.model})."
    except Exception as exc:
        return False, classify_llm_error(exc, config.provider)


@st.cache_resource(show_spinner=False)
def load_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the Hugging Face sentence-transformer embedding model on CPU."""
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as exc:
        logger.exception("Failed to load embedding model %s", EMBEDDING_MODEL_NAME)
        raise RuntimeError(
            f"Could not initialize embedding model '{EMBEDDING_MODEL_NAME}'. "
            "Verify internet access for first-time model download and installed dependencies."
        ) from exc


def clean_text(text: str) -> str:
    """Normalize whitespace and line breaks while preserving paragraph structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def format_file_size(size_bytes: int) -> str:
    """Format byte count into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _load_documents_from_temp(tmp_path: str, ext: str) -> List[Document]:
    """Load raw LangChain Documents from a temporary file path based on extension."""
    if ext == ".pdf":
        loader = PyPDFLoader(tmp_path)
        return loader.load()
    if ext == ".docx":
        loader = Docx2txtLoader(tmp_path)
        return loader.load()
    if ext == ".txt":
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                loader = TextLoader(tmp_path, encoding=encoding)
                return loader.load()
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode text file using UTF-8 or Latin-1 encoding.")
    raise ValueError(f"Unsupported file extension: {ext}")


def process_uploaded_file(
    filename: str,
    file_bytes: bytes,
    file_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> ProcessedDocument:
    """
    Validate, extract, clean, and chunk a single uploaded file.
    Raises ValueError with a user-friendly message on validation or parsing errors.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}' for '{filename}'. "
            "Supported formats: PDF, TXT, DOCX."
        )

    file_size = len(file_bytes)
    if file_size == 0:
        raise ValueError(f"'{filename}' is empty (0 bytes) and cannot be processed.")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"'{filename}' ({format_file_size(file_size)}) exceeds the "
            f"{format_file_size(MAX_FILE_SIZE_BYTES)} per-file limit."
        )

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            tmp_file.write(file_bytes)
            tmp_path = tmp_file.name

        raw_docs = _load_documents_from_temp(tmp_path, ext)
    except ValueError:
        raise
    except Exception as exc:
        logger.exception("Document extraction failed for %s", filename)
        raise ValueError(
            f"Failed to extract text from '{filename}'. The file may be corrupted or password-protected."
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    cleaned_docs: List[Document] = []
    for doc in raw_docs:
        cleaned_content = clean_text(doc.page_content)
        if not cleaned_content:
            continue

        raw_page = doc.metadata.get("page")
        page_num: Optional[int] = None
        if isinstance(raw_page, int):
            page_num = raw_page + 1

        metadata: Dict[str, Any] = {
            "source": filename,
            "file_id": file_id,
            "file_type": ext.lstrip(".").upper(),
            "file_size": file_size,
        }
        if page_num is not None:
            metadata["page"] = page_num

        cleaned_docs.append(Document(page_content=cleaned_content, metadata=metadata))

    if not cleaned_docs:
        raise ValueError(
            f"No readable text could be extracted from '{filename}'. "
            "If this is a scanned PDF, please upload a text-based PDF."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(cleaned_docs)

    if not chunks:
        raise ValueError(f"Text splitting produced no chunks for '{filename}'.")

    page_count = len(raw_docs) if ext == ".pdf" else None
    char_count = sum(len(doc.page_content) for doc in cleaned_docs)
    logger.info(
        "Extracted %d chars and %d chunks from '%s' (%s)",
        char_count,
        len(chunks),
        filename,
        ext.lstrip(".").upper(),
    )

    return ProcessedDocument(
        file_id=file_id,
        filename=filename,
        file_type=ext.lstrip(".").upper(),
        file_size=file_size,
        page_count=page_count,
        char_count=char_count,
        chunks=chunks,
    )


def build_vectorstore(documents: List[ProcessedDocument], embeddings: HuggingFaceEmbeddings) -> Optional[FAISS]:
    """Build a FAISS vector store from all processed document chunks."""
    all_chunks: List[Document] = []
    for doc in documents:
        all_chunks.extend(doc.chunks)

    if not all_chunks:
        return None

    try:
        vs = FAISS.from_documents(all_chunks, embeddings)
        logger.info(
            "FAISS index built with %d vectors from %d chunks.",
            vs.index.ntotal,
            len(all_chunks),
        )
        return vs
    except Exception as exc:
        logger.exception("FAISS indexing failed")
        raise RuntimeError("Failed to build FAISS vector index from document chunks.") from exc


def format_chat_history(messages: List[Dict[str, Any]], max_turns: int = 6) -> str:
    """Format recent conversation messages for prompt injection."""
    if not messages:
        return "No previous conversation."

    recent = messages[-(max_turns * 2) :]
    lines: List[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No previous conversation."


def format_retrieved_context(docs: List[Document]) -> str:
    """Format retrieved chunks with explicit source and page labels."""
    formatted_blocks: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        page_str = f" | Page: {page}" if page is not None else ""
        formatted_blocks.append(
            f"[Excerpt {idx} | Source: {source}{page_str}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted_blocks)


def _contextualize_query(llm: Any, question: str, chat_history_text: str) -> str:
    """Rewrite follow-up questions into standalone retrieval queries when history exists."""
    if not chat_history_text or chat_history_text == "No previous conversation.":
        return question

    try:
        prompt = ChatPromptTemplate.from_template(CONDENSE_QUESTION_TEMPLATE)
        chain = prompt | llm | StrOutputParser()
        rewritten = chain.invoke({"chat_history": chat_history_text, "question": question}).strip()
        return rewritten if rewritten else question
    except Exception:
        return question


_BROAD_QUERY_PATTERNS = (
    "summarise",
    "summarize",
    "summary",
    "what is this document about",
    "what is the document about",
    "what's this document about",
    "whats this document about",
    "about this document",
    "about the document",
    "main topic",
    "main topics",
    "key topic",
    "key topics",
    "key point",
    "key points",
    "important fact",
    "important facts",
    "key takeaway",
    "key takeaways",
    "overview",
    "brief me",
    "tldr",
    "tl;dr",
)


def _is_broad_summary_query(question: str) -> bool:
    """Detect broad document-overview or summarization requests."""
    q_norm = re.sub(r"\s+", " ", question.lower().strip())
    return any(pattern in q_norm for pattern in _BROAD_QUERY_PATTERNS)


def retrieve_representative_chunks(
    vectorstore: FAISS,
    max_chunks: int = 6,
) -> List[Tuple[Document, float]]:
    """
    Retrieve an evenly spaced, representative selection of chunks across the
    indexed document(s) for broad overview and summarization questions.
    """
    ordered_docs: List[Document] = []
    index_map = getattr(vectorstore, "index_to_docstore_id", {})
    docstore = getattr(vectorstore, "docstore", None)
    doc_dict = getattr(docstore, "_dict", {}) if docstore is not None else {}

    for idx in sorted(index_map.keys()):
        doc_id = index_map[idx]
        doc = doc_dict.get(doc_id)
        if doc is not None:
            ordered_docs.append(doc)

    if not ordered_docs:
        return []

    total = len(ordered_docs)
    if total <= max_chunks:
        selected = ordered_docs
    else:
        step = (total - 1) / (max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
        selected = [ordered_docs[i] for i in indices]

    logger.info(
        "Broad summary query: selected %d/%d representative chunks.",
        len(selected),
        total,
    )
    return [(doc, 1.0) for doc in selected]


def retrieve_relevant_chunks(
    vectorstore: FAISS,
    query: str,
    k: int = DEFAULT_TOP_K,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> List[Tuple[Document, float]]:
    """
    Retrieve top-k chunks from FAISS using cosine similarity derived from
    normalized-embedding squared L2 distance (1 - d^2 / 2) and filter out
    chunks below `relevance_threshold`.
    """
    try:
        raw_results = vectorstore.similarity_search_with_score(query, k=k)
    except Exception as exc:
        logger.exception("FAISS retrieval failed")
        raise RuntimeError("Semantic search failed while querying the vector database.") from exc

    filtered: List[Tuple[Document, float]] = []
    for doc, dist_sq in raw_results:
        # Embeddings are L2-normalized, so squared L2 distance d^2 = 2 - 2*cos(theta)
        cosine_sim = max(0.0, min(1.0, 1.0 - (float(dist_sq) / 2.0)))
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        preview = doc.page_content[:80].replace("\n", " ")
        logger.info(
            "Retrieved chunk | source=%s page=%s score=%.4f | preview=%s...",
            source,
            page,
            cosine_sim,
            preview,
        )
        if cosine_sim >= relevance_threshold:
            filtered.append((doc, cosine_sim))

    filtered.sort(key=lambda item: item[1], reverse=True)
    return filtered


def _extract_relevant_sentences(
    question: str,
    retrieved_pairs: List[Tuple[Document, float]],
    max_sentences: int = 6,
) -> List[Tuple[str, str, Optional[int], float]]:
    """
    Rank and extract the most relevant sentences from retrieved chunks without
    using any external LLM.
    Returns list of (sentence, source, page, score).
    """
    query_terms = {
        tok for tok in re.findall(r"[a-z0-9]+", question.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }

    scored_sentences: List[Tuple[float, str, str, Optional[int], float]] = []
    seen: set[str] = set()

    for doc, chunk_score in retrieved_pairs:
        source = str(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page")
        raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content.strip())

        for sent in raw_sentences:
            cleaned = sent.strip()
            if len(cleaned) < 20:
                continue
            norm_key = cleaned.lower()
            if norm_key in seen:
                continue
            seen.add(norm_key)

            sent_terms = set(re.findall(r"[a-z0-9]+", norm_key))
            overlap = len(query_terms & sent_terms) / max(1, len(query_terms)) if query_terms else 0.0
            combined_score = (0.7 * chunk_score) + (0.3 * overlap)
            scored_sentences.append((combined_score, cleaned, source, page, chunk_score))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    return [(s, src, pg, sc) for _, s, src, pg, sc in scored_sentences[:max_sentences]]


def generate_retrieval_only_answer(
    question: str,
    retrieved_pairs: List[Tuple[Document, float]],
) -> str:
    """
    Construct a structured, source-grounded response directly from retrieved
    document passages without calling any external LLM.
    """
    if not retrieved_pairs:
        return NOT_FOUND_MESSAGE

    is_broad = _is_broad_summary_query(question)
    lines = [
        "**Retrieval-Only Response** *(No external LLM used — extracted directly from matching document passages)*\n"
    ]

    if is_broad:
        # For broad overview / summarization queries, pick representative sentences
        # across all retrieved chunks rather than relying on query-term overlap.
        seen: set[str] = set()
        added = 0
        for doc, score in retrieved_pairs:
            source = str(doc.metadata.get("source", "Unknown"))
            page = doc.metadata.get("page")
            page_str = f", p. {page}" if page is not None else ""
            raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content.strip())
            chunk_picked = 0
            for sent in raw_sentences:
                cleaned = sent.strip()
                if len(cleaned) < 20:
                    continue
                key = cleaned.lower()
                if key in seen:
                    continue
                seen.add(key)
                lines.append(f"- {cleaned} *(Source: `{source}`{page_str})*")
                chunk_picked += 1
                added += 1
                if chunk_picked >= 2 or added >= 8:
                    break
            if added >= 8:
                break

        if added == 0:
            for doc, _ in retrieved_pairs[:4]:
                source = str(doc.metadata.get("source", "Unknown"))
                page = doc.metadata.get("page")
                page_str = f", p. {page}" if page is not None else ""
                excerpt = doc.page_content.strip().replace("\n", " ")[:320]
                lines.append(f"- {excerpt} *(Source: `{source}`{page_str})*")

        return "\n".join(lines)

    extracted = _extract_relevant_sentences(question, retrieved_pairs)
    if extracted:
        for sentence, source, page, score in extracted:
            page_str = f", p. {page}" if page is not None else ""
            lines.append(f"- {sentence} *(Source: `{source}`{page_str} • Relevance: {score:.0%})*")
    else:
        for doc, score in retrieved_pairs[:3]:
            source = str(doc.metadata.get("source", "Unknown"))
            page = doc.metadata.get("page")
            page_str = f", p. {page}" if page is not None else ""
            excerpt = doc.page_content.strip().replace("\n", " ")
            if len(excerpt) > 320:
                excerpt = excerpt[:317] + "..."
            lines.append(f"- {excerpt} *(Source: `{source}`{page_str} • Relevance: {score:.0%})*")

    return "\n".join(lines)


def _build_sources_payload(retrieved_pairs: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
    return [
        {
            "chunk_index": idx,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page"),
            "score": round(score, 4),
            "content": doc.page_content,
        }
        for idx, (doc, score) in enumerate(retrieved_pairs, start=1)
    ]


def answer_question(
    question: str,
    vectorstore: FAISS,
    chat_history: List[Dict[str, Any]],
    provider_config: Optional[ProviderConfig] = None,
    k: int = DEFAULT_TOP_K,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Execute the RAG pipeline in either:
    - Mode 1: Retrieval-Only Mode (when `provider_config` is None)
    - Mode 2: RAG + External LLM Mode (with automatic fallback to Retrieval-Only Mode on API error)
    """
    is_broad = _is_broad_summary_query(question)

    if provider_config is None:
        if is_broad:
            retrieved_pairs = retrieve_representative_chunks(vectorstore, max_chunks=max(k, 6))
        else:
            retrieved_pairs = retrieve_relevant_chunks(
                vectorstore, question, k=k, relevance_threshold=relevance_threshold
            )
        answer_text = generate_retrieval_only_answer(question, retrieved_pairs)
        return {
            "answer": answer_text,
            "sources": _build_sources_payload(retrieved_pairs),
            "mode": "retrieval_only",
            "fallback_reason": None,
            "provider_label": "Retrieval-Only Mode",
        }

    retrieved_pairs: List[Tuple[Document, float]] = []
    try:
        llm = create_llm(provider_config)
        history_text = format_chat_history(chat_history)

        if is_broad:
            retrieved_pairs = retrieve_representative_chunks(vectorstore, max_chunks=max(k, 6))
        else:
            search_query = _contextualize_query(llm, question, history_text)
            retrieved_pairs = retrieve_relevant_chunks(
                vectorstore, search_query, k=k, relevance_threshold=relevance_threshold
            )
        if not retrieved_pairs:
            return {
                "answer": NOT_FOUND_MESSAGE,
                "sources": [],
                "mode": "llm",
                "fallback_reason": None,
                "provider_label": f"{provider_config.provider} ({provider_config.model})",
            }

        context_text = format_retrieved_context([doc for doc, _ in retrieved_pairs])
        prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
        chain = prompt | llm | StrOutputParser()
        answer_text = chain.invoke(
            {
                "context": context_text,
                "chat_history": history_text,
                "question": question,
            }
        ).strip()

        return {
            "answer": answer_text,
            "sources": _build_sources_payload(retrieved_pairs),
            "mode": "llm",
            "fallback_reason": None,
            "provider_label": f"{provider_config.provider} ({provider_config.model})",
        }
    except Exception as exc:
        reason = classify_llm_error(exc, provider_config.provider)
        logger.warning("External LLM failed (%s); falling back to retrieval-only.", provider_config.provider)

        if not retrieved_pairs:
            if is_broad:
                retrieved_pairs = retrieve_representative_chunks(vectorstore, max_chunks=max(k, 6))
            else:
                retrieved_pairs = retrieve_relevant_chunks(
                    vectorstore, question, k=k, relevance_threshold=relevance_threshold
                )

        fallback_body = generate_retrieval_only_answer(question, retrieved_pairs)
        fallback_answer = (
            f"⚠️ **External LLM Unavailable** ({reason}) — *Automatic Retrieval-Only Fallback active.*\n\n"
            f"{fallback_body}"
        )
        return {
            "answer": fallback_answer,
            "sources": _build_sources_payload(retrieved_pairs),
            "mode": "fallback",
            "fallback_reason": reason,
            "provider_label": f"{provider_config.provider} (Fallback)",
        }
