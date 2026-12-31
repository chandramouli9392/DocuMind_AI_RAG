<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=220&section=header&text=DOCUMIND.AI&fontSize=65&fontColor=ffffff&fontAlignY=38&desc=Intelligent%20Document%20Understanding%20%7C%20RAG%20%7C%20AI&descAlignY=58&descSize=18&animation=fadeIn" width="100%" />

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&duration=3000&pause=900&color=36BCF7&center=true&vCenter=true&width=850&lines=Chat+with+your+documents.;Retrieve+knowledge+with+semantic+search.;Generate+grounded+AI+answers.;Your+documents.+Your+knowledge.+Your+AI." alt="Typing SVG" />

<br/>

### Transform documents into knowledge. Ask questions. Discover answers.

<p>
  <a href="https://github.com/chandramouli9392/DocuMind_AI_RAG">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" />
  </a>
  <img src="https://img.shields.io/badge/Version-2.0.0-2563EB?style=for-the-badge&logo=semanticrelease&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/AI-RAG-8B5CF6?style=for-the-badge" />
</p>

<p>
  <img src="https://img.shields.io/badge/LLM-Multi--Provider-success?style=flat-square" />
  <img src="https://img.shields.io/badge/Retrieval-FAISS-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/Embeddings-Hugging%20Face-yellow?style=flat-square&logo=huggingface" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" />
</p>

</div>

---

## 🧠 What is DOCUMIND.AI?

**DOCUMIND.AI** is an AI-powered document intelligence application built using Retrieval-Augmented Generation (RAG).

It transforms static documents into interactive knowledge sources. Upload your documents, ask questions in natural language, retrieve relevant information, and receive answers grounded in your uploaded content.

Unlike applications that depend entirely on an external LLM API, DOCUMIND.AI follows a fundamental principle:

<div align="center">

### ⚡ RAG IS MANDATORY. EXTERNAL LLM IS OPTIONAL.

**Your document retrieval workflow remains available even without an external API key.**

</div>

The application supports two operating modes:

| Mode | Description |
|---|---|
| 🔵 Retrieval-Only | Retrieves relevant document passages and constructs extractive answers without requiring an external LLM API. |
| 🟢 RAG + LLM | Retrieves relevant document context and uses a configured LLM provider to generate natural-language answers. |
| 🟡 Automatic Fallback | Falls back to retrieval-only responses when an external LLM provider encounters an error. |

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 📄 Intelligent Document Processing

- PDF document upload
- TXT document support
- DOCX document support
- Text extraction
- Intelligent text chunking
- Document preprocessing

</td>
<td width="50%">

### 🔍 Semantic Search

- Hugging Face embeddings
- Sentence Transformers
- FAISS vector indexing
- Similarity-based retrieval
- Relevance score filtering
- Context-aware retrieval

</td>
</tr>
<tr>
<td width="50%">

### 🤖 Multi-Provider AI

- Groq
- OpenAI
- Google Gemini
- Custom OpenAI-compatible APIs
- Optional API configuration
- Provider connection testing

</td>
<td width="50%">

### ⚡ Intelligent Fallback

- API-independent retrieval
- Automatic provider error handling
- Retrieval-only answer generation
- Source-based responses
- No mandatory external API key

</td>
</tr>
<tr>
<td width="50%">

### 📚 Source Attribution

- Retrieved source information
- Document filenames
- Page information where available
- Relevance scores
- Supporting text excerpts

</td>
<td width="50%">

### 🔐 Session-Aware Processing

- Session-specific document state
- Session-specific vector stores
- Session-specific chat history
- Visitor-level provider configuration
- Temporary file cleanup

</td>
</tr>
</table>

---

## 🎬 How DOCUMIND.AI Works

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&height=3&section=header" width="90%" />

### From Document Upload to Intelligent Answers

</div>

```mermaid
flowchart TD
    A["📄 Upload Document"] --> B["📖 Text Extraction"]
    B --> C["✂️ Text Chunking"]
    C --> D["🧠 Hugging Face Embeddings"]
    D --> E["⚡ FAISS Vector Database"]

    F["💬 User Question"] --> G["🔎 Semantic Search"]
    E --> G

    G --> H["📊 Relevance Filtering"]
    H --> I["📚 Retrieved Context"]

    I --> J{"LLM Provider Available?"}

    J -->|Yes| K["🤖 External LLM"]
    J -->|No| L["🔵 Retrieval-Only Mode"]

    K --> M["📝 Grounded Answer"]
    K -->|Provider Error| L

    L --> N["📄 Extractive Answer"]

    M --> O["📌 Source Attribution"]
    N --> O

    O --> P["✅ Answer to User"]
```

### 🔄 The RAG Pipeline

| Stage | Technology | Responsibility |
|---|---|---|
| Document ingestion | Streamlit + document loaders | Upload and process documents |
| Text extraction | PDF/DOCX/TXT loaders | Extract document content |
| Chunking | LangChain | Divide content into manageable chunks |
| Embeddings | Hugging Face | Convert text into semantic vectors |
| Vector database | FAISS | Store and search document embeddings |
| Retrieval | Semantic similarity search | Find relevant document passages |
| Generation | Optional external LLM | Generate context-grounded answers |
| Fallback | Retrieval-only engine | Provide answers without external LLM access |

---

## 🏗️ Technology Stack

<div align="center">

### Core Technologies

<img src="https://skillicons.dev/icons?i=python,git,github" />

<br/><br/>

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Application Framework | Streamlit |
| RAG Framework | LangChain |
| Embedding Model | Sentence Transformers |
| Embedding Provider | Hugging Face |
| Embedding Model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | FAISS |
| LLM Integration | Groq, OpenAI, Google Gemini |
| Custom Provider | OpenAI-compatible APIs |
| Version Control | Git and GitHub |
| Deployment | Streamlit Community Cloud |

</div>

---

## 🤖 Multi-Provider LLM Architecture

DOCUMIND.AI is designed to avoid dependence on a single LLM provider.

```mermaid
flowchart TD
    A["DOCUMIND.AI"] --> B["Provider Configuration"]

    B --> C["Groq"]
    B --> D["OpenAI"]
    B --> E["Google Gemini"]
    B --> F["Custom OpenAI-Compatible API"]

    C --> G["Provider Validation"]
    D --> G
    E --> G
    F --> G

    G --> H["RAG Answer Generation"]

    H --> I["Successful Response"]
    H --> J["Automatic Fallback"]

    J --> K["Retrieval-Only Answer"]
```

### Supported Providers

| Provider | Integration | Configuration |
|---|---|---|
| Groq | ChatGroq | API key |
| OpenAI | ChatOpenAI | API key |
| Google Gemini | ChatGoogleGenerativeAI | API key |
| Custom API | ChatOpenAI | API key + Base URL |

**Important:** External LLM providers are optional. The retrieval-only functionality does not require an external generation API.

---

## 🔵 Retrieval-Only Intelligence

One of the core capabilities of DOCUMIND.AI is its ability to operate without an external LLM.

When no provider is configured:

1. The user submits a question.
2. The question is converted into an embedding.
3. FAISS retrieves relevant document chunks.
4. Retrieved chunks are evaluated using relevance scores.
5. Relevant sentences are extracted and ranked.
6. A structured extractive response is returned.
7. Supporting sources are displayed.

This makes the application useful even when an external LLM service is unavailable.

---

## 📂 Supported Document Formats

| Format | Extension | Support |
|---|---|---|
| PDF | `.pdf` | ✅ |
| Word Document | `.docx` | ✅ |
| Text File | `.txt` | ✅ |

**Note:** Scanned PDFs containing images rather than extractable text may require OCR support.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/chandramouli9392/DocuMind_AI_RAG.git
```

### 2. Navigate to the Project

```bash
cd DocuMind_AI_RAG
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Launch DOCUMIND.AI

```bash
python -m streamlit run app.py
```

### 7. Open the Application

Visit:

```text
http://localhost:8501
```

🎉 DOCUMIND.AI is ready!

---

## 🔑 API Configuration

DOCUMIND.AI supports optional external LLM configuration.

You can use the provider configuration interface within the application or configure administrative provider credentials through Streamlit secrets or environment variables.

Example Streamlit secrets configuration:

```toml
GROQ_API_KEY = "your_groq_api_key"
OPENAI_API_KEY = "your_openai_api_key"
GOOGLE_API_KEY = "your_google_api_key"
```

**Security recommendations:**

- Never commit API keys to GitHub.
- Keep `secrets.toml` out of version control.
- Do not expose administrative API credentials in frontend code.
- Use session-only storage for visitor-provided API credentials.

**No API key? No problem.** Use Retrieval-Only Mode.

---

## 🛡️ Reliability and Session Isolation

DOCUMIND.AI includes application-level mechanisms designed to keep document processing and conversations session-specific.

- Session-local document state.
- Session-local FAISS vector stores.
- Session-local chat history.
- Session-level visitor provider configuration.
- Automatic fallback when an external provider fails.
- Temporary upload cleanup.

These mechanisms should be validated through concurrent-session testing before making production security or isolation guarantees.

---

## 📊 Project Highlights

<div align="center">

| Capability | Status |
|---|---|
| Document Upload | ✅ Implemented |
| Text Extraction | ✅ Implemented |
| Semantic Embeddings | ✅ Implemented |
| FAISS Vector Search | ✅ Implemented |
| Retrieval-Only Mode | ✅ Implemented |
| Optional LLM Providers | ✅ Implemented |
| Automatic Fallback | ✅ Implemented |
| Source Attribution | ✅ Implemented |
| Session-Aware State | ✅ Implemented |

</div>

---

## 🗺️ Roadmap

The following are potential future enhancements, not claims about existing functionality.

- [ ] OCR support for scanned documents.
- [ ] Advanced document summarization.
- [ ] Multi-document knowledge search improvements.
- [ ] Hybrid retrieval using semantic and keyword search.
- [ ] Retrieval evaluation and benchmarking.
- [ ] Document export and report generation.
- [ ] Advanced conversation management.
- [ ] Expanded automated testing.
- [ ] Enhanced document visualization.

---

## 💡 Example Questions

After uploading a document, try asking:

```text
What is this document about?

Summarise this document.

What are the main topics?

List the important facts.

Explain the key concepts.

Find the important dates and deadlines.

What does the document say about its policies?

Give me a detailed summary.
```

DOCUMIND.AI uses retrieved document content to support its answers.

---

## 👨‍💻 About the Developer

<div align="center">

### Chandramouli Boppana

AI/ML Engineer | Generative AI | RAG | Python

Building intelligent applications that connect AI with real-world problems.

<a href="https://github.com/chandramouli9392">
<img src="https://img.shields.io/badge/GitHub-Chandramouli-181717?style=for-the-badge&logo=github" />
</a>

<a href="https://github.com/chandramouli9392/DocuMind_AI_RAG">
<img src="https://img.shields.io/badge/Explore-DOCUMIND.AI-2563EB?style=for-the-badge&logo=github" />
</a>

</div>

---

## ⭐ Support the Project

If you find DOCUMIND.AI interesting:

- ⭐ Star this repository.
- 🍴 Fork the project.
- 🐛 Report bugs and suggest improvements.
- 💡 Contribute ideas and enhancements.

Your support motivates further development!

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=130&section=footer" width="100%" />

### DOCUMIND.AI

**Your Documents. Your Knowledge. Your AI.**

*Built with Python, RAG, FAISS, Hugging Face and ❤️.*

</div>
