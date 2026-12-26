import os
import re
from typing import Dict, List
import networkx as nx
from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")


def _get_driver():
    if not NEO4J_URI or not NEO4J_PASSWORD:
        return None
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))


def _safe_label(value: str, fallback: str) -> str:
    """Keep Cypher node labels / relationship types strictly alphanumeric + underscore."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value or "").strip("_")
    return cleaned if cleaned else fallback


def check_neo4j_health() -> Dict:
    """Return Neo4j connectivity status and node/edge counts."""
    driver = _get_driver()
    if driver is None:
        return {"connected": False, "nodes": 0, "edges": 0}
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            edges = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return {"connected": True, "nodes": nodes, "edges": edges}
    except Exception:
        return {"connected": False, "nodes": 0, "edges": 0}
    finally:
        driver.close()


def sync_networkx_to_neo4j(graph: nx.DiGraph) -> Dict[str, int]:
    """Clear existing TNAU nodes and push the NetworkX DiGraph into Neo4j Aura."""
    driver = _get_driver()
    if driver is None:
        return {"nodes": 0, "edges": 0}

    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            # Clear previous run so re-ingestion stays clean
            session.run("MATCH (n) DETACH DELETE n")

            for u, v, attrs in graph.edges(data=True):
                src_label = _safe_label(graph.nodes[u].get("type", "Entity"), "Entity")
                tgt_label = _safe_label(graph.nodes[v].get("type", "Entity"), "Entity")
                rel_type = _safe_label(attrs.get("relation", "RELATED_TO"), "RELATED_TO").upper()

                query = (
                    f"MERGE (a:{src_label} {{name: $src}}) "
                    f"MERGE (b:{tgt_label} {{name: $tgt}}) "
                    f"MERGE (a)-[:{rel_type}]->(b)"
                )
                session.run(query, src=str(u), tgt=str(v))

            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            edges = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return {"nodes": nodes, "edges": edges}
    finally:
        driver.close()


def retrieve_neo4j_context(query: str, max_triplets: int = 12) -> List[str]:
    """Find Neo4j nodes matching query keywords and return connected triplets."""
    driver = _get_driver()
    if driver is None:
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
    if not keywords:
        return []

    cypher = """
    MATCH (a)-[r]->(b)
    WHERE any(kw IN $keywords WHERE toLower(a.name) CONTAINS kw OR toLower(b.name) CONTAINS kw)
    RETURN a.name AS source, type(r) AS relation, b.name AS target
    LIMIT $limit
    """
    try:
        with driver.session(database=NEO4J_DATABASE) as session:
            records = session.run(cypher, keywords=keywords, limit=max_triplets)
            return [f"{rec['source']} --[{rec['relation']}]--> {rec['target']}" for rec in records]
    except Exception:
        return []
    finally:
        driver.close()
