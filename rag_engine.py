"""
DOCUMIND.AI - Core RAG Engine
Handles document loading, cleaning, chunking, Hugging Face embeddings,
FAISS vector indexing, retrieval, and Groq-powered answer generation.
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
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("documind")

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
SUPPORTED_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB per file
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4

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
    chunks: List[Document] = field(default_factory=list)


def get_groq_config() -> Tuple[Optional[str], str]:
    """
    Safely retrieve GROQ_API_KEY and GROQ_MODEL from Streamlit secrets
    or environment variables. Never logs or exposes the API key.
    """
    api_key: Optional[str] = None
    model_name: Optional[str] = None

    try:
        if "GROQ_API_KEY" in st.secrets:
            api_key = str(st.secrets["GROQ_API_KEY"]).strip()
        if "GROQ_MODEL" in st.secrets:
            model_name = str(st.secrets["GROQ_MODEL"]).strip()
    except Exception:
        # st.secrets raises if secrets.toml is absent or outside Streamlit runtime
        pass

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY", "").strip() or None
    if not model_name:
        model_name = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL

    return api_key, model_name


def classify_groq_error(exc: Exception) -> str:
    """Convert raw Groq/network exceptions into safe, user-friendly messages."""
    msg = str(exc).lower()
    if "401" in msg or "invalid api key" in msg or "authentication" in msg or "unauthorized" in msg:
        return (
            "Groq API authentication failed. Please verify that your `GROQ_API_KEY` "
            "is valid in `.streamlit/secrets.toml` or environment variables."
        )
    if "429" in msg or "rate limit" in msg or "too many requests" in msg:
        return (
            "Groq API rate limit reached. Please wait a moment and try your question again."
        )
    if "404" in msg or "model" in msg and ("not found" in msg or "decommissioned" in msg or "does not exist" in msg):
        return (
            "The configured Groq model is unavailable or unsupported. "
            "Please update `GROQ_MODEL` (e.g. `openai/gpt-oss-120b`) in your configuration."
        )
    if "timeout" in msg or "connection" in msg or "network" in msg or "503" in msg or "502" in msg:
        return (
            "Unable to reach the Groq API service right now. Please check your internet connection and retry."
        )
    return "An unexpected error occurred while generating the answer with Groq. Please try again."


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


@st.cache_resource(show_spinner=False)
def get_llm(api_key: str, model_name: str, temperature: float = 0.1, max_tokens: int = 1024) -> ChatGroq:
    """Initialize and cache the ChatGroq LLM client."""
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")
    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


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

    return ProcessedDocument(
        file_id=file_id,
        filename=filename,
        file_type=ext.lstrip(".").upper(),
        file_size=file_size,
        page_count=page_count,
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
        return FAISS.from_documents(all_chunks, embeddings)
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


def _contextualize_query(llm: ChatGroq, question: str, chat_history_text: str) -> str:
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


def answer_question(
    question: str,
    vectorstore: FAISS,
    llm: ChatGroq,
    chat_history: List[Dict[str, Any]],
    k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """
    Execute the full RAG pipeline:
    1. Contextualize follow-up query (if history exists) for better semantic search.
    2. Retrieve top-k relevant chunks from FAISS.
    3. Format retrieved context and conversation history.
    4. Generate grounded answer using Groq ChatGroq.
    5. Return answer + exact source attribution metadata.
    """
    history_text = format_chat_history(chat_history)
    search_query = _contextualize_query(llm, question, history_text)

    try:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )
        retrieved_docs = retriever.invoke(search_query)
    except Exception as exc:
        logger.exception("FAISS retrieval failed")
        raise RuntimeError("Semantic search failed while querying the vector database.") from exc

    if not retrieved_docs:
        return {
            "answer": (
                "I could not find any relevant information in the uploaded documents "
                "to answer your question."
            ),
            "sources": [],
        }

    context_text = format_retrieved_context(retrieved_docs)
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke(
        {
            "context": context_text,
            "chat_history": history_text,
            "question": question,
        }
    ).strip()

    sources = [
        {
            "chunk_index": idx,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page"),
            "content": doc.page_content,
        }
        for idx, doc in enumerate(retrieved_docs, start=1)
    ]

    return {
        "answer": answer,
        "sources": sources,
    }
