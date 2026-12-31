<div align="center">

# 🧠 DOCUMIND.AI

<<<<<<< Updated upstream
### ⚡ Enterprise-Style AI Document Intelligence & RAG Platform

**Your Documents. Your Knowledge. One Intelligent Assistant.**

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&duration=3000&pause=1000&color=00D9FF&center=true&vCenter=true&width=750&lines=Upload+Documents+%7C+Ask+Questions;Powered+by+Retrieval-Augmented+Generation;Transforming+Documents+into+Knowledge;Intelligent+Conversations+with+Your+Data" alt="Typing SVG" />

<br/>

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
<img src="https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge" />
<img src="https://img.shields.io/badge/FAISS-Vector_DB-00A98F?style=for-the-badge" />
<img src="https://img.shields.io/badge/HuggingFace-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />

<br/><br/>

<a href="#-features">Features</a> •
<a href="#-architecture">Architecture</a> •
<a href="#-tech-stack">Tech Stack</a> •
<a href="#-installation">Installation</a> •
<a href="#-deployment">Deployment</a>

</div>
=======
> **"Your Documents. Your Knowledge. One Intelligent Assistant."**
> **"RAG IS MANDATORY. EXTERNAL LLM IS OPTIONAL."**

![Python](https://img.shields.io/badge/Python-3.10%2B-0F172A?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-App-1D4ED8?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-0F172A?style=flat-square)
![FAISS](https://img.shields.io/badge/VectorDB-FAISS-1D4ED8?style=flat-square)
![Multi-LLM](https://img.shields.io/badge/LLM-Optional%20Multi--Provider-0F172A?style=flat-square)
>>>>>>> Stashed changes

---

## 🌟 Overview

<<<<<<< Updated upstream
**DOCUMIND.AI** is an intelligent, production-oriented **Retrieval-Augmented Generation (RAG)** platform that transforms static documents into an interactive knowledge assistant.

Upload your documents, ask questions in natural language, and receive context-aware answers backed by relevant document excerpts.

Whether you're working with research papers, business reports, technical documentation, or organizational knowledge, DOCUMIND.AI makes information accessible through intelligent conversations.

### 💡 What Makes DOCUMIND.AI Special?

- 📂 Upload and process multiple documents simultaneously.
- 🔍 Retrieve relevant information using semantic search.
- 🧠 Generate context-aware answers using an integrated LLM.
- 💬 Maintain conversational context across follow-up questions.
- 📑 View original source excerpts and PDF page references.
- ⚡ Search your knowledge base using FAISS vector indexing.

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 📁 Multi-Document Intelligence

- PDF, TXT and DOCX support.
- Multiple document uploads.
- File validation and size checks.
- Corrupted-file handling.

</td>
<td width="50%">

### 🔍 Semantic Search

- Sentence Transformer embeddings.
- FAISS vector database.
- Context-aware retrieval.
- Optimized text chunking.

</td>
</tr>
<tr>
<td width="50%">

### 🤖 AI-Powered Conversations

- Natural-language question answering.
- Context-aware responses.
- Conversational memory.
- Follow-up question understanding.

</td>
<td width="50%">

### 📚 Source Transparency

- Mandatory source attribution.
- Retrieved text excerpts.
- Original document filenames.
- PDF page number references.

</td>
</tr>
<tr>
<td width="50%">

### ⚙️ Knowledge Management

- Remove individual documents.
- Reset the knowledge base.
- Clear conversation history.
- Independent session controls.

</td>
<td width="50%">

### 🎨 Interactive Dashboard

- Streamlit-powered interface.
- Real-time document processing.
- Expandable source panels.
- User-friendly chat experience.

</td>
</tr>
</table>

---

## 🏗️ Architecture

<div align="center">

### How DOCUMIND.AI Works

</div>

```mermaid
flowchart TD
    A["📂 Upload Documents"] --> B["📄 Document Loaders"]
    B --> C["✂️ Text Extraction & Chunking"]
    C --> D["🧠 Sentence Transformer Embeddings"]
    D --> E[("⚡ FAISS Vector Database")]

    F["💬 User Question"] --> G["🔎 Semantic Retrieval"]
    E --> G

    G --> H["📚 Relevant Document Context"]
    H --> I["🤖 LLM Generation"]
    I --> J["💡 Context-Aware Answer"]

    J --> K["📑 Source Attribution"]
    K --> L["🖥️ Streamlit Chat Interface"]

    style A fill:#2563eb,color:#fff
    style E fill:#059669,color:#fff
    style I fill:#7c3aed,color:#fff
    style J fill:#0891b2,color:#fff
    style L fill:#ea580c,color:#fff
=======
**DOCUMIND.AI** is a provider-independent **Retrieval-Augmented Generation (RAG)** platform built with **Streamlit**, **LangChain**, **FAISS**, and **Hugging Face Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`).

It works out-of-the-box in **Retrieval-Only Mode** with **no API key required**, and seamlessly upgrades to **RAG + LLM Mode** when an administrator or visitor connects **Groq**, **OpenAI**, **Google Gemini**, or a **Custom OpenAI-Compatible API**.

---

## 🏗️ Dual-Mode RAG Architecture

```mermaid
flowchart LR
    A[📄 PDF / TXT / DOCX] --> B[🧹 Text Extraction & Cleaning]
    B --> C[✂️ RecursiveCharacterTextSplitter]
    C --> D[🧠 all-MiniLM-L6-v2 Embeddings]
    D --> E[(⚡ Session-Isolated FAISS Index)]
    F[👤 User Question] --> G[🔍 FAISS Similarity Search + Threshold]
    E --> G
    G --> H{External LLM Configured?}
    H -- No --> I[📘 Retrieval-Only Response]
    H -- Yes --> J[🤖 External LLM Synthesis]
    J -- API Error / Timeout --> I
    I --> K[📚 Grounded Answer + View Sources]
    J --> K
>>>>>>> Stashed changes
```

### 🔄 RAG Pipeline

| Stage | Process | Technology |
|---|---|---|
| 01 | Document ingestion | PyPDF, DOCX, Text Loaders |
| 02 | Text processing | LangChain Text Splitters |
| 03 | Embedding generation | Hugging Face Sentence Transformers |
| 04 | Vector indexing | FAISS |
| 05 | Semantic retrieval | Similarity Search |
| 06 | Answer generation | LLM Integration |
| 07 | Source attribution | Retrieved Document Metadata |
| 08 | User interaction | Streamlit |

---

## 🛠️ Tech Stack

<<<<<<< Updated upstream
<div align="center">

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend & UI | Streamlit |
| AI Framework | LangChain |
| Embedding Model | Sentence Transformers |
| Vector Database | FAISS |
| Language Models | LLM Integration |
| Document Processing | PyPDF, python-docx |
| Environment Management | Python Virtual Environment |
| Deployment | Streamlit Community Cloud |
| Version Control | Git & GitHub |

</div>

---

## ⚙️ Core Configuration

### Text Processing

| Parameter | Value |
|---|---|
| Chunk Size | 800 |
| Chunk Overlap | 150 |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| Supported Files | PDF, TXT, DOCX |

### Environment Variables

Configure your LLM credentials using Streamlit Secrets or environment variables.

**Option 1: Streamlit Secrets**

Create `.streamlit/secrets.toml`:

```toml
LLM_API_KEY = "your_api_key"
LLM_MODEL = "your_supported_model"
```

**Option 2: Environment Variables**

Windows PowerShell:

```powershell
$env:LLM_API_KEY="your_api_key"
$env:LLM_MODEL="your_supported_model"
```

Linux / macOS:

```bash
export LLM_API_KEY="your_api_key"
export LLM_MODEL="your_supported_model"
```

Never hardcode or commit API credentials to GitHub.
=======
- **Mode 1 — Retrieval-Only Mode (No API Key Required)**: Always-active chat panel retrieves top-k relevant chunks with similarity scores, filters below a configurable relevance threshold, extracts matching sentences, and returns source-grounded answers.
- **Mode 2 — Optional Multi-Provider LLM Support**: Supports **Groq**, **OpenAI**, **Google Gemini**, and **Custom OpenAI-Compatible APIs** via `AI MODEL CONFIGURATION (OPTIONAL)` in the sidebar with live `Connect & Test` validation.
- **Automatic Retrieval-Only Fallback**: If an external LLM fails (invalid key, rate limit, timeout, network error, unsupported model), DOCUMIND.AI automatically falls back to Retrieval-Only Mode using the already retrieved chunks without crashing.
- **Administrator & Visitor Priority**:
  1. Visitor-selected & validated provider (session-only, never persisted)
  2. Administrator-configured provider (from Streamlit Secrets / env)
  3. Retrieval-Only Mode
- **Multi-User Session Isolation**: Each visitor gets an isolated `st.session_state` knowledge base, FAISS index, chat history, and temporary credentials.
- **Source Attribution**: Both modes display document filename, PDF page number (when available), retrieval relevance score, and full chunk excerpts under **View Sources**.
>>>>>>> Stashed changes

---

## 🔐 Optional API Configuration

<<<<<<< Updated upstream
```text
DOCUMIND.AI/
│
├── app.py                    # Streamlit dashboard and chat interface
│
├── rag_engine.py             # Core RAG pipeline and retrieval engine
│
├── requirements.txt          # Project dependencies
│
├── req.py                    # Reference dependency list
│
├── langchaintesting.txt      # Sample document for testing
│
├── README.md                 # Project documentation
│
├── .gitignore                # Excludes secrets and cache files
│
└── .streamlit/
    └── config.toml            # Streamlit configuration
```

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
=======
DOCUMIND.AI runs without any API keys. To optionally enable an administrator-configured LLM, add any subset of the following to `.streamlit/secrets.toml` (gitignored) or Streamlit Cloud Secrets:

```toml
# Optional: Groq
GROQ_API_KEY = "your_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"

# Optional: OpenAI
OPENAI_API_KEY = "your_openai_api_key"
OPENAI_MODEL = "gpt-4o-mini"

# Optional: Google Gemini
GOOGLE_API_KEY = "your_google_api_key"
GOOGLE_MODEL = "gemini-2.0-flash"
>>>>>>> Stashed changes
```

```bash
cd DOCUMIND-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
<<<<<<< Updated upstream
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Credentials

Create `.streamlit/secrets.toml` and configure your LLM credentials.

### 5. Launch the Application

```bash
streamlit run app.py
```

<div align="center">

🎉 **DOCUMIND.AI is ready!**

</div>
=======
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```
>>>>>>> Stashed changes

---

## ☁️ Deployment

<<<<<<< Updated upstream
Deploy DOCUMIND.AI using **Streamlit Community Cloud**.

1. Push your project to a GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **New App**.
4. Connect your GitHub repository.
5. Set the main file path to `app.py`.
6. Configure your application secrets under Advanced Settings.
7. Click **Deploy**.

**Important:** Never upload `.streamlit/secrets.toml` to GitHub.

---

## 🔮 Future Enhancements

- [ ] Support for Excel and PowerPoint documents.
- [ ] Advanced hybrid search (keyword + semantic).
- [ ] Document-level access control.
- [ ] Multi-user authentication.
- [ ] Chat history persistence.
- [ ] Document summarization.
- [ ] OCR for scanned PDFs.
- [ ] Reranking for improved retrieval accuracy.
- [ ] Enterprise-ready API integration.
- [ ] Multi-agent document intelligence.

---

## 🎯 Use Cases

| Domain | Applications |
|---|---|
| 🎓 Education | Research papers, study materials, notes |
| 🏢 Enterprise | Internal knowledge bases and reports |
| ⚖️ Legal | Contracts and legal documentation |
| 🏥 Healthcare | Medical documentation and research |
| 💻 Technology | Technical documentation and manuals |
| 📊 Business | Financial reports and business insights |

---

## 👨‍💻 Developer

<div align="center">

### Chandramouli Boppana

**AI/ML Engineer | Generative AI | RAG | AI Agents**

Building intelligent systems that transform data into actionable knowledge.

<a href="https://github.com/chandramouli9392">
<img src="https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github" />
</a>

<a href="https://www.linkedin.com/in/chandramouli-boppana33/">
<img src="https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin" />
</a>

<a href="https://github.com/chandramouli9392/DocuMind_AI_RAG">
<img src="https://img.shields.io/badge/Project-Repository-2EA44F?style=for-the-badge&logo=github" />
</a>

<br/><br/>

<img src="https://komarev.com/ghpvc/?username=chandramouli9392&label=Repository%20Visitors&color=blueviolet&style=flat" />

### ⭐ If you find DOCUMIND.AI interesting, consider giving it a star!

**Turning Documents into Intelligence. One Query at a Time. 🚀**

</div>
=======
1. Push the repository to GitHub (`.streamlit/secrets.toml` and `venv/` are excluded by `.gitignore`).
2. Open [share.streamlit.io](https://share.streamlit.io) → **New app**, select your repository and branch, and set **Main file path** to `app.py`.
3. *(Optional)* Under **App Settings → Secrets**, add any administrator provider keys (`GROQ_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`). Leave Secrets empty to deploy in **Retrieval-Only Mode**.
4. Click **Deploy**.
>>>>>>> Stashed changes
