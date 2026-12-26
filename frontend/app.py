import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000").rstrip("/")

st.set_page_config(
    page_title="TNAU Paddy Schemes - Hybrid RAG",
    page_icon="🌾",
    layout="wide",
)

st.title("🌾 Tamil Nadu Paddy Schemes Chatbot")
st.caption("Hybrid RAG: ChromaDB + NetworkX + Neo4j Aura + Self-Reflection Grading (Retry if score < 6)")


def get_health():
    try:
        res = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None


def render_eval_badge(score, feedback, retried, initial_score):
    if score <= 0:
        return
    if retried and initial_score is not None:
        label = f"🔁 **Self-Reflection Retried:** `{initial_score}/10` → **`{score}/10`**"
    else:
        icon = "✅" if score >= 6 else "⚠️"
        label = f"{icon} **Quality Score:** **`{score}/10`**"
    st.caption(label)
    if feedback:
        with st.expander(f"📝 Evaluator Feedback ({score}/10)"):
            st.markdown(feedback)


# --- Sidebar: Status, Toggles & Ingestion ---
with st.sidebar:
    st.header("System Status")
    health = get_health()

    if health:
        st.success("Backend connected")
        st.write(f"**Model:** `{health.get('model')}`")
        st.write(f"**Vector DB Ready:** {'✅ Yes' if health.get('vector_db_ready') else '❌ Not indexed yet'}")
        st.write(f"**NetworkX:** {health.get('graph_nodes', 0)} nodes / {health.get('graph_edges', 0)} edges")
        neo4j_status = "🟢 Connected" if health.get("neo4j_connected") else "⚪ Not connected"
        st.write(
            f"**Neo4j Aura:** {neo4j_status} "
            f"({health.get('neo4j_nodes', 0)} nodes / {health.get('neo4j_edges', 0)} edges)"
        )
    else:
        st.error("Backend unreachable. Check if Docker container is running.")

    st.divider()
    st.header("Knowledge Base")

    st.subheader("Retrieval Mode")
    use_vector = st.toggle("Vector DB (ChromaDB)", value=True)
    use_graph = st.toggle("Knowledge Graph (NetworkX)", value=True)
    use_neo4j = st.toggle("Neo4j Aura DB", value=False)

    active_sources = []
    if use_vector:
        active_sources.append("Vector DB")
    if use_graph:
        active_sources.append("NetworkX")
    if use_neo4j:
        active_sources.append("Neo4j Aura")
    mode_label = " + ".join(active_sources) if active_sources else "None selected"
    st.caption(f"Active mode: **{mode_label}**")

    max_graph_docs = st.slider("Max chunks for KG extraction", min_value=5, max_value=60, value=25, step=5)
    top_k = st.slider("Vector chunks to retrieve (top_k)", min_value=1, max_value=8, value=4)

    if st.button("🔄 Scrape & Build Knowledge Base", use_container_width=True):
        with st.spinner("Scraping TNAU Agritech Portal, building ChromaDB, NetworkX & syncing Neo4j Aura..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ingest",
                    json={"max_graph_docs": max_graph_docs},
                    timeout=180,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(
                        f"Indexed {data['chunks_indexed']} chunks | "
                        f"NetworkX: {data['graph_nodes']}n/{data['graph_edges']}e | "
                        f"Neo4j: {data.get('neo4j_nodes', 0)}n/{data.get('neo4j_edges', 0)}e!"
                    )
                    st.rerun()
                else:
                    st.error(f"Error ({resp.status_code}): {resp.text}")
            except Exception as e:
                st.error(f"Request failed: {e}")

    with st.expander("View Sample Graph Triplets"):
        if st.button("Load Graph Sample"):
            try:
                g = requests.get(f"{BACKEND_URL}/graph?limit=30", timeout=10).json()
                triplets = g.get("sample_triplets", [])
                if not triplets:
                    st.info("Graph is empty. Run ingestion first.")
                else:
                    for t in triplets:
                        st.markdown(f"- `{t['source']}` **[{t['relation']}]** `{t['target']}`")
            except Exception as e:
                st.error(f"Failed to load graph: {e}")


# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_eval_badge(
                msg.get("score", 0),
                msg.get("feedback", ""),
                msg.get("retried", False),
                msg.get("initial_score"),
            )
            triplets = msg.get("graph_triplets", [])
            sources = msg.get("sources", [])
            if triplets:
                with st.expander(f"🕸️ Knowledge Graph Triplets ({len(triplets)})"):
                    for t in triplets:
                        st.markdown(f"- `{t}`")
            if sources:
                with st.expander(f"📄 Vector RAG Sources ({len(sources)})"):
                    for i, s in enumerate(sources, 1):
                        st.markdown(f"**{i}. {s['section']}**\n> {s['snippet']}")

prompt = st.chat_input("Ask about Tamil Nadu paddy schemes (e.g., SRI Demo, subsidies, eligibility)...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Searching & evaluating ({mode_label})..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={
                        "question": prompt,
                        "top_k": top_k,
                        "use_vector": use_vector,
                        "use_graph": use_graph,
                        "use_neo4j": use_neo4j,
                    },
                    timeout=90,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    raw_answer = data.get("answer", "No response returned.")
                    display_answer = f"**Mode:** `{mode_label}`\n\n{raw_answer}"
                    triplets = data.get("graph_triplets", [])
                    sources = data.get("sources", [])
                    score = data.get("score", 0)
                    feedback = data.get("feedback", "")
                    retried = data.get("retried", False)
                    initial_score = data.get("initial_score")

                    st.markdown(display_answer)
                    render_eval_badge(score, feedback, retried, initial_score)

                    if triplets:
                        with st.expander(f"🕸️ Knowledge Graph Triplets ({len(triplets)})"):
                            for t in triplets:
                                st.markdown(f"- `{t}`")
                    if sources:
                        with st.expander(f"📄 Vector RAG Sources ({len(sources)})"):
                            for i, s in enumerate(sources, 1):
                                st.markdown(f"**{i}. {s['section']}**\n> {s['snippet']}")

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": display_answer,
                            "graph_triplets": triplets,
                            "sources": sources,
                            "score": score,
                            "feedback": feedback,
                            "retried": retried,
                            "initial_score": initial_score,
                        }
                    )
                else:
                    err_msg = f"Backend error ({resp.status_code}): {resp.text}"
                    st.error(err_msg)
            except Exception as e:
                st.error(f"Could not reach backend: {e}")
