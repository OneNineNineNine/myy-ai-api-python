from __future__ import annotations

import os
import uuid
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

from app.services.cache_service import response_cache

load_dotenv()

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    length_function=len,
)

COLLECTION_NAME = "my_knowledge_base"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v2")
# Chroma 默认 L2 距离：越小越相似。超过该值视为不相关，不注入 prompt。
RAG_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "1.2"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
EMBED_BATCH_SIZE = 25

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PERSIST_DIR = os.path.join(_BASE_DIR, "chroma_db")

ChunkDict = dict[str, Any]


class BailianEmbeddings(Embeddings):
    def __init__(self) -> None:
        super().__init__()
        self.client = OpenAI(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            timeout=30,
        )
        self.model = EMBEDDING_MODEL

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prepared: list[str] = []
        for t in texts:
            text = t.strip() if isinstance(t, str) else str(t).strip()
            prepared.append(text or " ")

        all_embeddings: list[list[float]] = []
        for i in range(0, len(prepared), EMBED_BATCH_SIZE):
            batch = prepared[i:i + EMBED_BATCH_SIZE]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
            )
            all_embeddings.extend([item.embedding for item in response.data])
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        query = (text or "").strip() or " "
        return self.embed_documents([query])[0]


embedding_model = BailianEmbeddings()
vector_store: Optional[Chroma] = None


def _create_vector_store() -> Chroma:
    os.makedirs(PERSIST_DIR, exist_ok=True)
    return Chroma(
        embedding_function=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )


def get_vector_store() -> Chroma:
    global vector_store
    if vector_store is None:
        vector_store = _create_vector_store()
    return vector_store


vector_store = _create_vector_store()


def add_documents_to_kb(
    documents: list[str],
    metadatas: Optional[list[dict[str, Any]]] = None,
) -> str:
    clean_docs: list[str] = []
    for doc in documents:
        doc_str = doc.strip() if isinstance(doc, str) else str(doc).strip()
        if doc_str:
            clean_docs.append(doc_str)

    if not clean_docs:
        return "no_content"

    resolved_metadatas: list[dict[str, Any]]
    if metadatas is None:
        resolved_metadatas = [{"source": f"doc_{i}"} for i in range(len(clean_docs))]
    elif len(metadatas) < len(clean_docs):
        resolved_metadatas = list(metadatas) + [
            {"source": f"doc_{i}"} for i in range(len(metadatas), len(clean_docs))
        ]
    else:
        resolved_metadatas = metadatas[:len(clean_docs)]

    ids = [str(uuid.uuid4()) for _ in clean_docs]
    get_vector_store().add_texts(
        texts=clean_docs,
        metadatas=resolved_metadatas,
        ids=ids,
    )
    response_cache.clear()
    return "knowledge_base_updated"


def retrieve_relevant_chunks(
    query: str,
    top_k: int = RAG_TOP_K,
    max_distance: float = RAG_MAX_DISTANCE,
) -> list[ChunkDict]:
    query = (query or "").strip()
    if not query:
        return []

    cache_key = f"rag:{top_k}:{max_distance}:{query}"
    cached = response_cache.get(cache_key)
    if isinstance(cached, list):
        return cached

    try:
        results = get_vector_store().similarity_search_with_score(query, k=top_k)
    except Exception as e:
        print(f"检索知识库失败: {e}")
        return []

    chunks: list[ChunkDict] = [
        {"text": doc.page_content, "metadata": doc.metadata, "score": score}
        for doc, score in results
        if score is not None and float(score) <= max_distance
    ]
    response_cache.set(cache_key, chunks)
    return chunks


def list_knowledge_sources() -> list[dict[str, Any]]:
    try:
        data = get_vector_store().get()
    except Exception:
        return []

    metadatas = data.get("metadatas") or []
    doc_count: dict[str, int] = {}
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        source = str(meta.get("source", "未知文件"))
        doc_count[source] = doc_count.get(source, 0) + 1
    return [{"filename": k, "chunks": v} for k, v in doc_count.items()]


def delete_document_by_source(filename: str) -> int:
    store = get_vector_store()
    data = store.get(where={"source": filename})
    ids = data.get("ids") or []
    if ids:
        store.delete(ids=ids)
        response_cache.clear()
    return len(ids)


def clear_knowledge_base() -> None:
    global vector_store
    store = get_vector_store()
    try:
        store.delete_collection()
    except Exception as e:
        print(f"删除集合时出错（可忽略）: {e}")
    vector_store = _create_vector_store()
    response_cache.clear()
