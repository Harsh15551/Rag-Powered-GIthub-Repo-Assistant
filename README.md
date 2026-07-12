<div align="center">

# 🧠 CodeRAG

### RAG-Powered GitHub Repository Assistant

*Clone any public GitHub repo → Index its codebase → Ask natural-language questions → Get cited answers.*

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-orange)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-yellow)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

</div>

---

## 🚀 Overview

**CodeRAG** is an agentic Retrieval-Augmented Generation (RAG) system that ingests any public GitHub repository and lets you ask natural-language questions about its codebase. It clones the repo, semantically chunks source files, embeds them into a FAISS vector store, and uses a Groq-powered LLM (Llama 3.3 70B) to synthesise concise, cited answers.

### ✨ Key Features

- **📥 Repo Ingestion** — Clone & index any public GitHub repo via a API call
- **🔍 Semantic Search** — FAISS-powered vector similarity search with cosine normalisation
- **🤖 Agentic RAG** — Multi-round retrieval with automatic query rewriting when context is insufficient
- **📎 File Citations** — Every answer includes source file paths & relevance scores
- **⚡ Fast & Free** — Local embeddings (no API cost) + Groq's lightning-fast inference
- **🌐 Language-Aware Chunking** — Respects Python, JS, TS, Java, Go, Rust, and more function/class boundaries

---

## 🏗️ Architecture

```
User (Browser / Swagger UI)
       │
       ▼
  ┌──────────┐
  │ main.py  │  ← FastAPI Server (4 endpoints)
  └────┬─────┘
       │
  ┌────▼──────────────────────────────────────────┐
  │          /ingest  (Indexing Pipeline)           │
  │  repo_cloner → chunker → vector_store           │
  │  (clone)      (split)    (embed + FAISS index)  │
  └─────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────┐
  │          /query  (RAG Pipeline)                  │
  │  vector_store → agent.py → rag_chain → LLM      │
  │  (retrieve)    (rewrite?)  (answer)    (Groq)   │
  └─────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| API Framework | **FastAPI** + **Uvicorn** |
| LLM | **Groq** (Llama 3.3 70B Versatile) |
| Embeddings | **HuggingFace** `all-MiniLM-L6-v2` (local, free) |
| Vector Store | **FAISS** (Facebook AI Similarity Search) |
| Orchestration | **LangChain** (LCEL chains, output parsers) |
| Data Validation | **Pydantic v2** |
| Git Integration | **GitPython** |

---

## 📁 Project Structure

```
CodeRAG/
├── main.py              # FastAPI app — /ingest, /query, /delete, /health
├── agent.py             # Agentic RAG — multi-round retrieval + query rewriting
├── rag_chain.py         # Base RAG chain — single-pass retrieval + LLM answer
├── vector_store.py      # FAISS index — create, load, search, delete
├── chunker.py           # Language-aware semantic chunking
├── repo_cloner.py       # GitHub clone + source file walker
├── schemas.py           # Pydantic request/response models
├── config.py            # Centralised settings from .env
├── requirements.txt     # All Python dependencies
├── .env.example         # Template for environment variables
└── .gitignore
```

---

## ⚡ Quick Start

### 1. Clone the project

```bash
git clone https://github.com/YourUsername/CodeRAG.git
cd CodeRAG
```

### 2. Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

> 🔑 Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys)

### 5. Run the server

```bash
uvicorn main:app --reload --port 8000
```

### 6. Open Swagger UI

Visit **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** for the interactive API docs.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Clone & index a GitHub repo into the vector store |
| `POST` | `/query` | Ask a question about an indexed repo |
| `DELETE` | `/repo` | Remove a repo's clone + vector index |
| `GET`  | `/health` | Health check |

### Example: Ingest a Repo

```json
POST /ingest
{
  "repo_url": "https://github.com/facebook/react"
}

}
```


--- "question": "How does React's reconciliation algorithm work?"
}
```

####### Query Response

```json
{
  "answer": "React's reconciliation uses a fiber-based diffing...",
  "citations": [
    {
      "file_path": "src/reconciler/ReactFiber.js",
      "relevance_score": 0.92,
      "snippet": "function reconcileChildFibers..."
    }
  ],
  "model_used": "llama-3.3-70b-versatile",
  "tokens_used": 4200
}
```

---

## 🔄 How It Works

### Ingestion Pipeline (`/ingest`)

```
1. GitPython clones the repo (depth=1, single_branch=True)
2. collect_source_files() walks the tree, filters by extension + size
3. chunk_documents() splits files into ~1500 char chunks with 200 char overlap
4. create_vector_store() embeds each chunk via all-MiniLM-L6-v2 → saves to FAISS
```

### Query Pipeline (`/query`)

```
1. agentic_query() calls similarity_search() → top 6 chunks
2. _rewrite_query() asks LLM "is context sufficient?" → yes/no
3. If no → rewrites query → re-retrieves → accumulates chunks
4. _build_context() formats all chunks → sends to ChatGroq (Llama 3.3 → answer + citations
```

---

## 🧪 Example Queries

After indexing `facebook/react`:

- *"What is the purpose of the Fiber reconciler?"*
- *"How does React handle concurrent rendering?"*
- *"Explain the diffing algorithm in ReactFiber.js"*

---

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| `404: No vector index found` | Call `/ingest` first to index the repo |
| `Groq API key invalid` | Check `.env` has valid `GROQ_API_KEY` |
| `git clone fails on Windows` | Clear `__pycache__` and re-run |
| Poor answer quality | Re-ingest after `/delete` to remove old index |

---

## 📈 Future Enhancements

- [ ] Add hybrid search (keyword + semantic)
- [ ] Support private repos via GitHub PAT
- [ ] Stream responses via SSE
- [ ] Add caching layer (Redis)
- [ ] Deploy with Docker + FastAPI

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repo
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m "feat: add amazing feature"`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📜 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [LangChain](https://github.com/langchain-ai/langchain) — LLM orchestration framework
- [FAISS](https://github.com/facebookresearch/faiss) — Facebook AI Similarity Search
- [Groq](https://groq.com) — Fast LLM inference
- [Sentence Transformers](https://www.sbert.net) — Local embedding models
- [FastAPI](https://fastapi.tiangolo.com) — Modern Python web framework

---

<div align="center">

**Built with ❤️ using Python, FastAPI, LangChain & Groq**

*If this project helped you, consider giving it a ⭐ on GitHub!*

</div>
