import os
from typing import List
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

DATA_DIR = os.getenv("DATA_DIR", "/app/data")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")
COLLECTION_NAME = "tnau_paddy_schemes"


def get_embeddings() -> OpenAIEmbeddings:
    """Initialize OpenAI embeddings using the configured model."""
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    return OpenAIEmbeddings(model=model)


def _get_client() -> chromadb.PersistentClient:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


def index_documents(docs: List[Document]) -> int:
    """
    Rebuild the ChromaDB collection safely without deleting the SQLite folder
    out from under an active client handle.
    """
    if not docs:
        return 0

    client = _get_client()
    # Delete existing collection if present so re-ingestion stays duplicate-free
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        client=client,
    )
    return len(docs)


def get_vector_store() -> Chroma:
    """Load the persisted ChromaDB vector store."""
    client = _get_client()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        client=client,
    )


def retrieve_similar(query: str, k: int = 4) -> List[Document]:
    """Retrieve the top-k semantically similar scheme chunks for a query."""
    if not os.path.exists(CHROMA_DIR):
        return []

    vector_store = get_vector_store()
    return vector_store.similarity_search(query, k=k)
