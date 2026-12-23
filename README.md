# 🧠 DOCUMIND.AI
### Enterprise-Style AI Document Intelligence & RAG Platform

> **"Your Documents. Your Knowledge. One Intelligent Assistant."**

![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-App-1D4ED8?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-0F172A?style=flat-square)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-1D4ED8?style=flat-square)
![Groq](https://img.shields.io/badge/LLM-Groq%20API-0F172A?style=flat-square)

---

## 🌟 Overview

**DOCUMIND.AI** is a production-oriented **Retrieval-Augmented Generation (RAG)** platform built with **Streamlit**, **LangChain**, **FAISS**, **Hugging Face Sentence Transformers**, and **Groq API**.

Upload one or multiple documents (`.pdf`, `.txt`, `.docx`), ask natural-language questions, inspect exact source excerpts and PDF page numbers, and maintain conversational context across follow-up questions.

---

## 🏗️ RAG Architecture

```mermaid
flowchart LR
    A[📄 PDF / TXT / DOCX] --> B[🧹 Text Extraction & Cleaning]
    B --> C[✂️ RecursiveCharacterTextSplitter]
    C --> D[🧠 all-MiniLM-L6-v2 Embeddings]
    D --> E[(⚡ FAISS Vector Index)]
    F[👤 User Question + History] --> G[🔍 Semantic Similarity Search]
    G --> E
    E --> H[📚 Top-K Document Chunks]
    H --> I[📝 LangChain Prompt Template]
    I --> J[⚡ Groq ChatGroq LLM]
    J --> K[✨ Grounded Answer + Source Citations]
```

---

## ✨ Key Features

- **Multi-Format Document Upload**: Supports `.pdf`, `.txt`, and `.docx` simultaneously with validation, size checks, and corrupted-file handling.
- **Genuine Semantic Search**: Embeds document chunks (`chunk_size=800`, `chunk_overlap=150`) using `sentence-transformers/all-MiniLM-L6-v2` and indexes them in **FAISS**.
- **Groq-Powered Generation**: Uses `ChatGroq` (`langchain-groq`) with configurable `GROQ_API_KEY` and `GROQ_MODEL`.
- **Conversational Memory**: Maintains chat history in Streamlit session state and resolves follow-up references while retrieving fresh context from FAISS for every question.
- **Mandatory Source Attribution**: Every answer includes an expandable **View Sources** panel displaying the retrieved chunks, source filenames, and PDF page numbers.
- **Independent Controls**: Remove individual documents, reset the knowledge base, or clear chat history independently.

---

## 📂 Project Structure

```text
DOCUMIND.AI/
│
├── app.py                   # Streamlit dashboard, chat UI, and session management
├── rag_engine.py            # Document loaders, chunking, FAISS indexing, and Groq RAG chain
├── requirements.txt         # Installable Python dependencies
├── req.py                   # Reference dependency list
├── langchaintesting.txt     # Sample document for quick testing
├── README.md                # Project documentation
├── .gitignore               # Excludes secrets, venv, and cache files
│
└── .streamlit/
    └── config.toml          # Streamlit theme and server configuration
```

---

## 🔐 Groq API Configuration

**Never hardcode or commit API keys to GitHub.**

DOCUMIND.AI reads credentials securely from `st.secrets` or environment variables:

- `GROQ_API_KEY` — Your Groq API key
- `GROQ_MODEL` — A supported Groq model ID (default: `openai/gpt-oss-120b`)

### Option 1: Local `.streamlit/secrets.toml` (gitignored)

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_actual_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

### Option 2: Environment Variables

```bash
export GROQ_API_KEY="your_actual_api_key"
export GROQ_MODEL="llama-3.3-70b-versatile"
```

---

## 🚀 Local Execution

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd DOCUMIND-AI
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure `.streamlit/secrets.toml`** (see above)

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Streamlit Community Cloud Deployment

1. Push your project to a GitHub repository (ensure `.streamlit/secrets.toml` is **not** committed — it is excluded by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** (or **App Settings → Secrets** after creation) and add:
   ```toml
   GROQ_API_KEY = "your_actual_api_key"
   GROQ_MODEL = "openai/gpt-oss-120b"
   ```
5. Click **Deploy**.
