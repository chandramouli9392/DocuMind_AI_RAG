import streamlit as st
import torch
from typing import Any
from pydantic import PrivateAttr

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.language_models.llms import LLM

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ==========================================
# CUSTOM FLAN-T5 LLM
# ==========================================

class FlanT5LLM(LLM):

    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()

    def __init__(self, tokenizer, model, **kwargs):
        super().__init__(**kwargs)

        self._tokenizer = tokenizer
        self._model = model

    @property
    def _llm_type(self):
        return "flan-t5-custom"

    @property
    def _identifying_params(self):
        return {
            "model": "google/flan-t5-small"
        }

    def _call(self, prompt: str, stop=None, **kwargs):

        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        )

        inputs = {
            key: value.to(self._model.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():

            outputs = self._model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False
            )

        answer = self._tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return answer


# ==========================================
# STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Ask About This Website")

st.markdown(
    """
    Welcome to **DocuMind AI**.

    Ask questions about the website content using
    Retrieval-Augmented Generation (RAG).
    """
)


# ==========================================
# LOAD RAG PIPELINE
# ==========================================

@st.cache_resource
def load_rag():

    # 1. Load Documents
    loader = TextLoader(
        "langchaintesting.txt",
        encoding="utf-8"
    )

    docs = loader.load()

    if not docs:
        raise ValueError("No documents found.")

    # 2. Split Documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("Document splitting produced no chunks.")

    # 3. Load Hugging Face Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 4. Create FAISS Vector Database
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    # 5. Configure Retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    # 6. Load FLAN-T5 Model
    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    # 7. Configure CPU/GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    # 8. Initialize Custom LLM
    llm = FlanT5LLM(
        tokenizer=tokenizer,
        model=model
    )

    # 9. RAG Prompt
    prompt = PromptTemplate.from_template(
        """Answer the question using only the context below.

If the answer is not available in the context,
say: "I can only answer based on this website."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    # 10. Build RAG Chain
    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return rag_chain


# ==========================================
# INITIALIZE APPLICATION
# ==========================================

try:

    with st.spinner(
        "Loading documents and AI models..."
    ):

        rag = load_rag()

    st.success("DocuMind AI is ready!")

except Exception as e:

    st.error("Unable to initialize DocuMind AI.")

    st.exception(e)

    st.stop()


# ==========================================
# USER QUERY INTERFACE
# ==========================================

question = st.text_input(
    "Ask a question related to this website:",
    placeholder="Example: What is an AI Agent?"
)


# ==========================================
# GENERATE ANSWER
# ==========================================

if question:

    with st.spinner(
        "Searching knowledge base and generating answer..."
    ):

        try:

            answer = rag.invoke(question)

            st.subheader("📌 Answer")

            st.write(answer)

        except Exception as e:

            st.error("Unable to generate an answer.")

            st.exception(e)
