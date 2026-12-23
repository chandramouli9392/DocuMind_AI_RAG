import streamlit as st
import torch
from typing import Any

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.language_models.llms import LLM

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ----------------------------
# Custom FLAN-T5 LLM
# ----------------------------

class FlanT5LLM(LLM):

    tokenizer: Any
    model: Any

    @property
    def _llm_type(self):
        return "flan-t5-custom"

    @property
    def _identifying_params(self):
        return {
            "model": "google/flan-t5-small"
        }

    def _call(self, prompt: str, stop=None, **kwargs):

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        )

        # Move inputs to the model's device
        inputs = {
            key: value.to(self.model.device)
            for key, value in inputs.items()
        }

        # Generate response
        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return answer


# ----------------------------
# Streamlit Configuration
# ----------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Ask About This Website")

st.write(
    "Ask questions based on the website content "
    "using an AI-powered Retrieval-Augmented Generation system."
)


# ----------------------------
# Load RAG Pipeline
# ----------------------------

@st.cache_resource
def load_rag():

    # Document Loading
    loader = TextLoader(
        "langchaintesting.txt",
        encoding="utf-8"
    )

    docs = loader.load()

    # Text Splitting
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = splitter.split_documents(docs)

    # Hugging Face Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # FAISS Vector Database
    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    # Load FLAN-T5 Model
    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    # Initialize Custom LLM
    llm = FlanT5LLM(
        tokenizer=tokenizer,
        model=model
    )

    # RAG Prompt Template
    prompt = PromptTemplate.from_template(
        """Answer the question using only the context below.

If the answer is not available in the context, say:
"I can only answer based on this website."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    # RAG Chain
    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    return rag_chain


# ----------------------------
# Initialize Application
# ----------------------------

try:

    with st.spinner("Loading AI models and knowledge base..."):

        rag = load_rag()

    st.success("DocuMind AI is ready!")

except Exception as e:

    st.error("Unable to initialize the RAG application.")

    st.exception(e)

    st.stop()


# ----------------------------
# User Query Interface
# ----------------------------

question = st.text_input(
    "Ask a question related to this website:",
    placeholder="Example: What is an AI Agent?"
)


# ----------------------------
# Generate Answer
# ----------------------------

if question:

    with st.spinner("Searching knowledge base and generating answer..."):

        try:

            answer = rag.invoke(question)

            st.subheader("📌 Answer")

            st.write(answer)

        except Exception as e:

            st.error("Error generating the response.")

            st.exception(e)
