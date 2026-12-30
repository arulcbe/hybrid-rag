# 🌾 Tamil Nadu Paddy Schemes Chatbot (Hybrid RAG + Guardrails + Self-Reflection + Evals)

A production-ready, Dockerized Python Gen AI chatbot built here. It answers questions about Tamil Nadu paddy schemes from the [TNAU Agritech Portal](https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs) by combining **Standard Vector RAG (ChromaDB)**, **Knowledge Graph RAG (NetworkX + Neo4j Aura)**, **layered Input Guardrails**, a **Self-Reflection (LLM-as-a-Judge) retry loop**, and an **automated offline evaluation suite**.

---

## ✨ Key Features

- **Hybrid RAG Retrieval:** Toggle independently between:
  - **Vector DB Only** (ChromaDB semantic search)
  - **NetworkX Only** (local Knowledge Graph triplet traversal)
  - **Neo4j Aura** (cloud Graph DB synced via Cypher `MERGE`)
  - **Hybrid Mode** (any combination of the above)
- **Live Online Scraping & Hybrid Chunking:** Scrapes the TNAU Agritech Portal on demand via `/ingest`, extracting both category index summaries (State Level Schemes, Central Schemes) and structured HTML leaf-table rows.
- **Input Guardrails (`backend/app/guardrails.py`):** Runs before retrieval in order of speed/cost:
  1. **Length Check:** Caps input queries at 500 characters.
  2. **Prompt Injection Detection:** Blocks jailbreak / instruction-override attempts instantly via regex.
  3. **PII Redaction:** Masks Indian phone numbers, Aadhaar, PAN, and email addresses before sending queries to OpenAI.
  4. **Topic Filter:** Lightweight structured-output check that keeps conversations focused on Tamil Nadu paddy and agricultural schemes.
- **Self-Reflection (LLM-as-a-Judge):** Every generated answer is automatically scored from `1–10` on faithfulness, relevance, and completeness. If the score is `< 6`, the backend retries once with expanded retrieval and evaluator feedback.
- **Offline Evaluation Suite (`backend/evals/`):** Benchmarks retrieval modes against a curated golden dataset (`golden_dataset.json`) covering broad lists, specific schemes, graph entities, and guardrail cases.
- **Full UI Transparency:** Displays quality scores, evaluator feedback, matched graph triplets (`source --[RELATION]--> target`), and cited ChromaDB source snippets alongside every answer.
- **Production-Ready Docker Setup:** FastAPI + Streamlit containers with a `/health` check, `depends_on: condition: service_healthy`, persistent volumes, and a proper `.gitignore`.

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
     │                     ├──► NetworkX DiGraph (/app/data/graph.json)
     │                     └──► Neo4j Aura (Cypher MERGE sync)
     ├── /graph   ──► Sample triplets & graph stats
     ├── /health  ──► Readiness & index status (ChromaDB, NetworkX, Neo4j)
     └── /chat    ──► Input Guardrails (Length / Injection / PII / Topic)
                           └──► Hybrid Retriever (Vector + NetworkX + Neo4j)
                                     └──► Generator LLM (Markdown formatted)
                                               └──► Evaluator LLM (Score 1-10)
                                                         └──► Retry once if score < 6


To Run : 

docker compose up --build