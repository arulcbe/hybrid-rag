import os
from typing import Any, Dict, List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from app.guardrails import run_input_guardrails


from app.graph_rag import (
    build_knowledge_graph,
    get_graph_summary,
    load_graph,
    retrieve_graph_context,
)
from app.neo4j_rag import (
    check_neo4j_health,
    retrieve_neo4j_context,
    sync_networkx_to_neo4j,
)
from app.scraper import scrape_schemes
from app.vector_rag import CHROMA_DIR, index_documents, retrieve_similar

load_dotenv()

app = FastAPI(
    title="TNAU Paddy Schemes Hybrid RAG API",
    description="Combines ChromaDB Vector RAG, NetworkX Knowledge Graph, Neo4j Aura, and Self-Reflection grading.",
    version="1.2.0",
)

SCORE_THRESHOLD = 6
MAX_RETRIES = 1


class IngestRequest(BaseModel):
    url: str | None = Field(default=None, description="Optional override URL to scrape.")
    max_graph_docs: int = Field(default=25, ge=1, le=100, description="Max chunks sent for KG extraction.")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question about Tamil Nadu paddy schemes.")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of vector chunks to retrieve.")
    use_vector: bool = Field(default=True, description="Enable ChromaDB Vector RAG.")
    use_graph: bool = Field(default=True, description="Enable NetworkX Knowledge Graph RAG.")
    use_neo4j: bool = Field(default=False, description="Enable Neo4j Aura Graph RAG.")


class EvaluationResult(BaseModel):
    score: int = Field(..., ge=1, le=10, description="Quality score from 1 (poor) to 10 (excellent).")
    feedback: str = Field(..., description="Brief explanation of the score and what could be improved.")


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]
    graph_triplets: List[str]
    score: int
    feedback: str
    retried: bool
    initial_score: int | None = None


HYBRID_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions about Tamil Nadu paddy schemes "
            "from the TNAU Agritech Portal.\n"
            "Rules:\n"
            "1. Use ONLY the provided context below to give an accurate, grounded answer.\n"
            "2. Format your answer clearly in clean Markdown (use concise bullet points, bold "
            "scheme names and subsidy amounts, and short paragraphs so it is easy to read).\n"
            "3. If the information is not present in the context, state that clearly instead of guessing.\n"
            "{feedback_section}\n\n"
            "--- VECTOR RAG CONTEXT (Document Excerpts) ---\n"
            "{vector_context}\n\n"
            "--- GRAPH RAG CONTEXT (Knowledge Graph Triplets) ---\n"
            "{graph_context}",
        ),
        ("human", "{question}"),
    ]
)

EVALUATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict evaluator grading a RAG chatbot's answer.\n"
            "Score the answer from 1 to 10 based on:\n"
            "- Faithfulness (strictly grounded in the provided context, no hallucinations)\n"
            "- Relevance (directly answers the user's question)\n"
            "- Completeness & Clarity (includes key details/subsidies/eligibility and is clearly formatted)\n"
            "Give a score below 6 if the answer misses key facts that exist in the context, is vague, or refuses unnecessarily.",
        ),
        (
            "human",
            "Question: {question}\n\n"
            "Context:\n{vector_context}\n{graph_context}\n\n"
            "Candidate Answer:\n{answer}",
        ),
    ]
)


def _get_llm(temperature: float = 0.2) -> ChatOpenAI:
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=temperature)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Check API health and current index status for ChromaDB, NetworkX, and Neo4j."""
    graph_info = get_graph_summary(limit=0)
    neo4j_info = check_neo4j_health()
    return {
        "status": "ok",
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "vector_db_ready": os.path.exists(CHROMA_DIR),
        "graph_nodes": graph_info["nodes"],
        "graph_edges": graph_info["edges"],
        "neo4j_connected": neo4j_info["connected"],
        "neo4j_nodes": neo4j_info["nodes"],
        "neo4j_edges": neo4j_info["edges"],
    }


@app.post("/ingest")
def ingest_data(payload: IngestRequest | None = None) -> Dict[str, Any]:
    """Scrape TNAU Agritech Portal online, rebuild ChromaDB, NetworkX graph, and sync to Neo4j Aura."""
    req = payload or IngestRequest()
    try:
        docs = scrape_schemes(url=req.url)
        if not docs:
            raise HTTPException(status_code=400, detail="No content could be extracted from the source URL.")

        chunks_indexed = index_documents(docs)
        graph_stats = build_knowledge_graph(docs, max_docs=req.max_graph_docs)
        neo4j_stats = sync_networkx_to_neo4j(load_graph())

        return {
            "status": "success",
            "chunks_indexed": chunks_indexed,
            "graph_nodes": graph_stats["nodes"],
            "graph_edges": graph_stats["edges"],
            "neo4j_nodes": neo4j_stats["nodes"],
            "neo4j_edges": neo4j_stats["edges"],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.get("/graph")
def graph_overview(limit: int = 50) -> Dict[str, Any]:
    """Inspect the NetworkX knowledge graph stats and sample triplets."""
    return get_graph_summary(limit=limit)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer user questions using Vector RAG, NetworkX, Neo4j Aura, or Hybrid RAG with Self-Reflection."""
    if not request.use_vector and not request.use_graph and not request.use_neo4j:
        return ChatResponse(
            answer="Please enable at least one retrieval source (**Vector DB**, **NetworkX**, or **Neo4j Aura**) in the sidebar.",
            sources=[],
            graph_triplets=[],
            score=0,
            feedback="No retrieval source selected.",
            retried=False,
        )
   # <--- ADD THE GUARDRAILS BLOCK RIGHT HERE --->
    allowed, clean_question, block_reason, pii_redacted = run_input_guardrails(request.question)
    if not allowed:
        return ChatResponse(
            answer=f"🛡️ {block_reason}",
            sources=[],
            graph_triplets=[],
            score=0,
            feedback="Blocked by input guardrail before retrieval.",
            retried=False,
        )

    # Use clean_question (PII-redacted) for retrieval and LLM generation below
    request.question = clean_question
    # <--- END OF GUARDRAILS BLOCK --->
    
    vector_docs = retrieve_similar(request.question, k=request.top_k) if request.use_vector else []
    graph_triplets: List[str] = []

    if request.use_graph:
        graph_triplets.extend(retrieve_graph_context(request.question))
    if request.use_neo4j:
        graph_triplets.extend(retrieve_neo4j_context(request.question))

    # Deduplicate triplets while preserving order
    graph_triplets = list(dict.fromkeys(graph_triplets))

    if not vector_docs and not graph_triplets:
        return ChatResponse(
            answer="No matching data found for the selected retrieval mode(s). Make sure you've clicked **Scrape & Build Knowledge Base** first.",
            sources=[],
            graph_triplets=[],
            score=0,
            feedback="No context retrieved.",
            retried=False,
        )

    gen_chain = HYBRID_RAG_PROMPT | _get_llm(temperature=0.2)
    eval_chain = EVALUATOR_PROMPT | _get_llm(temperature=0).with_structured_output(EvaluationResult)

    feedback_section = ""
    retried = False
    initial_score: int | None = None
    answer = ""
    evaluation = EvaluationResult(score=1, feedback="")

    for attempt in range(MAX_RETRIES + 1):
        vector_context = "\n\n".join(
            f"[Excerpt {i + 1} | Section: {doc.metadata.get('section', 'General')}]\n{doc.page_content}"
            for i, doc in enumerate(vector_docs)
        ) or "Disabled or none retrieved."

        graph_context = "\n".join(f"- {t}" for t in graph_triplets) or "Disabled or none matched."

        result = gen_chain.invoke(
            {
                "vector_context": vector_context,
                "graph_context": graph_context,
                "question": request.question,
                "feedback_section": feedback_section,
            }
        )
        answer = result.content

        evaluation = eval_chain.invoke(
            {
                "question": request.question,
                "vector_context": vector_context,
                "graph_context": graph_context,
                "answer": answer,
            }
        )

        if attempt == 0:
            initial_score = evaluation.score

        if evaluation.score >= SCORE_THRESHOLD or attempt == MAX_RETRIES:
            break

        # Score < 6: retry once with wider retrieval and evaluator feedback
        retried = True
        feedback_section = (
            f"\nIMPORTANT — Your previous attempt scored {evaluation.score}/10. "
            f"Fix these issues in this retry: {evaluation.feedback}"
        )
        if request.use_vector:
            vector_docs = retrieve_similar(request.question, k=min(request.top_k + 4, 10))
        retry_triplets: List[str] = []
        if request.use_graph:
            retry_triplets.extend(retrieve_graph_context(request.question, max_triplets=20))
        if request.use_neo4j:
            retry_triplets.extend(retrieve_neo4j_context(request.question, max_triplets=20))
        graph_triplets = list(dict.fromkeys(retry_triplets))

    sources = [
        {
            "section": doc.metadata.get("section", "General"),
            "source": doc.metadata.get("source", ""),
            "snippet": doc.page_content[:240] + ("..." if len(doc.page_content) > 240 else ""),
        }
        for doc in vector_docs
    ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        graph_triplets=graph_triplets,
        score=evaluation.score,
        feedback=evaluation.feedback,
        retried=retried,
        initial_score=initial_score,
    )
