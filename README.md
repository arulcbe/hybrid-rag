# 🌾 Tamil Nadu Paddy Schemes Chatbot (Hybrid RAG + Self-Reflection)

A Dockerized, Python-based Gen AI chatbot built for the **Week 3 Buildathan**. It answers questions about Tamil Nadu paddy schemes from the [TNAU Agritech Portal](https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs) by combining **Standard Vector RAG (ChromaDB)**, **Knowledge Graph RAG (NetworkX)**, and a **Self-Reflection (LLM-as-a-Judge) retry loop**.

---

## ✨ Key Features

- **Hybrid RAG Retrieval:** Toggle independently between:
  - **Vector DB Only** (ChromaDB semantic search)
  - **Knowledge Graph Only** (NetworkX triplet traversal)
  - **Hybrid Mode** (Vector + Graph combined)
- **Live Online Scraping & Hybrid Chunking:** Scrapes the TNAU Agritech Portal on demand via `/ingest`, extracting both category index summaries (e.g., State Level Schemes, Central Schemes) and structured HTML table rows.
- **Self-Reflection (LLM-as-a-Judge):** Every generated answer is automatically scored from `1–10` on faithfulness, relevance, and completeness. If the score is `< 6`, the backend retries once with expanded retrieval and evaluator feedback.
- **Full Transparency in UI:** Displays quality scores, evaluator feedback, matched NetworkX triplets (`source --[RELATION]--> target`), and retrieved ChromaDB source snippets alongside every answer.
- **2-App Docker Compose Setup:** Clean separation between FastAPI backend and Streamlit frontend, with persistent local volumes for ChromaDB and `graph.json`.

---

## 🏗️ Architecture

```text
User (Browser)
     │
     ▼
Streamlit Frontend (:8501)
     │  HTTP (Docker internal network: http://backend:8000)
     ▼
FastAPI Backend (:8000)
     ├── /ingest  ──► Live Scraper (BeautifulSoup + lxml)
     │                     ├──► ChromaDB (/app/data/chroma_db)
     │                     └──► NetworkX DiGraph (/app/data/graph.json)
     ├── /graph   ──► Sample triplets & graph stats
     ├── /health  ──► Readiness & index status
     └── /chat    ──► Hybrid Retriever (Vector + Graph)
                           └──► Generator LLM (Markdown formatted)
                                     └──► Evaluator LLM (Score 1-10)
                                               └──► Retry once if score < 6
