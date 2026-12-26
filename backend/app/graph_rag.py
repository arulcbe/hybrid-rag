import json
import os
import re
from typing import Dict, List, Literal
import networkx as nx
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
GRAPH_PATH = os.path.join(DATA_DIR, "graph.json")

NodeType = Literal["Scheme", "Beneficiary", "District", "Officer", "Benefit"]
RelationType = Literal["PROVIDES", "ELIGIBLE_FOR", "AVAILABLE_IN", "MANAGED_BY"]


class Triplet(BaseModel):
    source: str = Field(..., description="Short, clean entity name (e.g., scheme or program name).")
    source_type: NodeType = Field(..., description="Type of the source node.")
    relation: RelationType = Field(..., description="Relationship connecting source to target.")
    target: str = Field(..., description="Short, clean entity name (e.g., benefit, district, officer).")
    target_type: NodeType = Field(..., description="Type of the target node.")


class TripletList(BaseModel):
    triplets: List[Triplet] = Field(default_factory=list)


EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a knowledge graph extractor for Tamil Nadu agricultural schemes. "
            "Extract clear, concise factual triplets from the provided text.\n"
            "Allowed node types: Scheme, Beneficiary, District, Officer, Benefit.\n"
            "Allowed relations:\n"
            "- PROVIDES (Scheme -> Benefit/Input/Subsidy)\n"
            "- ELIGIBLE_FOR (Scheme -> Beneficiary type such as SF/MF, Women, SC/ST)\n"
            "- AVAILABLE_IN (Scheme -> District/Area)\n"
            "- MANAGED_BY (Scheme -> Officer/Department)\n"
            "Keep entity names short and consistent. Return an empty list if no clear facts exist.",
        ),
        ("human", "Text:\n{text}"),
    ]
)


def _get_llm() -> ChatOpenAI:
    model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    return ChatOpenAI(model=model, temperature=0)


def build_knowledge_graph(docs: List[Document], max_docs: int = 25) -> Dict[str, int]:
    """
    Extract triplets from scraped documents using the LLM,
    build a NetworkX DiGraph, and persist it to graph.json.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    graph = nx.DiGraph()

    if not docs:
        return {"nodes": 0, "edges": 0}

    llm = _get_llm().with_structured_output(TripletList)
    chain = EXTRACTION_PROMPT | llm

    # Limit batch size for fast Buildathan demos and minimal API cost
    for doc in docs[:max_docs]:
        try:
            result: TripletList = chain.invoke({"text": doc.page_content})
            for t in result.triplets:
                src = t.source.strip()
                tgt = t.target.strip()
                if not src or not tgt or src.lower() == tgt.lower():
                    continue
                graph.add_node(src, type=t.source_type)
                graph.add_node(tgt, type=t.target_type)
                graph.add_edge(src, tgt, relation=t.relation)
        except Exception:
            # Skip any single chunk that fails extraction so ingestion completes
            continue

    data = nx.node_link_data(graph)
    with open(GRAPH_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}


def load_graph() -> nx.DiGraph:
    """Load the persisted NetworkX graph from disk."""
    if not os.path.exists(GRAPH_PATH):
        return nx.DiGraph()
    with open(GRAPH_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data, directed=True)


def get_graph_summary(limit: int = 100) -> Dict:
    """Return graph stats and a sample of edges for the /graph API endpoint."""
    graph = load_graph()
    edges = []
    for u, v, attrs in list(graph.edges(data=True))[:limit]:
        edges.append(
            {
                "source": u,
                "source_type": graph.nodes[u].get("type", "Unknown"),
                "relation": attrs.get("relation", "RELATED_TO"),
                "target": v,
                "target_type": graph.nodes[v].get("type", "Unknown"),
            }
        )
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "sample_triplets": edges,
    }


def retrieve_graph_context(query: str, max_triplets: int = 12) -> List[str]:
    """
    Find nodes matching keywords in the user query and return
    their incoming/outgoing edges as readable triplet strings.
    """
    graph = load_graph()
    if graph.number_of_nodes() == 0:
        return []

    stop_words = {
        "what", "which", "where", "who", "how", "are", "the", "for", "and",
        "with", "from", "that", "this", "can", "get", "under", "about", "tell",
        "tamil", "nadu", "paddy", "scheme", "schemes", "farmers", "farmer",
    }
    keywords = [
        w for w in re.findall(r"[a-zA-Z0-9]+", query.lower())
        if len(w) >= 3 and w not in stop_words
    ]

    matched_nodes = set()
    for node in graph.nodes():
        node_lower = str(node).lower()
        if any(kw in node_lower for kw in keywords):
            matched_nodes.add(node)

    # Fallback: if no keyword matched directly, return top high-degree edges
    triplets: List[str] = []
    seen = set()
    if matched_nodes:
        for node in matched_nodes:
            for u, v, attrs in graph.out_edges(node, data=True):
                rel = attrs.get("relation", "RELATED_TO")
                key = (u, rel, v)
                if key not in seen:
                    seen.add(key)
                    triplets.append(f"{u} --[{rel}]--> {v}")
            for u, v, attrs in graph.in_edges(node, data=True):
                rel = attrs.get("relation", "RELATED_TO")
                key = (u, rel, v)
                if key not in seen:
                    seen.add(key)
                    triplets.append(f"{u} --[{rel}]--> {v}")
            if len(triplets) >= max_triplets:
                break

    return triplets[:max_triplets]
