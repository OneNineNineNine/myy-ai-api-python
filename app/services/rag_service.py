import os
import uuid
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
    length_function=len,
)


class BailianEmbeddings:
    def __init__(self):
        self.client = OpenAI(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            timeout=30,
        )
        self.model = "text-embedding-v1"  # 或 text-embedding-v2

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # 清洗
        clean_texts = []
        for t in texts:
            if isinstance(t, str):
                t_str = t.strip()
            else:
                t_str = str(t).strip()
            if t_str:
                clean_texts.append(t_str)
        if not clean_texts:
            return []

        # 分批处理（每次最多 25 条）
        batch_size = 25
        all_embeddings = []
        for i in range(0, len(clean_texts), batch_size):
            batch = clean_texts[i:i+batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )
            all_embeddings.extend([item.embedding for item in response.data])
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


embedding_model = BailianEmbeddings()

vector_store = Chroma(
    embedding_function=embedding_model,
    collection_name="my_knowledge_base",
)


def add_documents_to_kb(documents: List[str], metadatas: List[Dict] = None) -> str:
    clean_docs = []
    for doc in documents:
        if isinstance(doc, str):
            doc_str = doc.strip()
        else:
            doc_str = str(doc).strip()
        if doc_str:
            clean_docs.append(doc_str)

    if not clean_docs:
        return "no_content"

    if metadatas is None:
        metadatas = [{"source": f"doc_{i}"} for i in range(len(clean_docs))]
    else:
        if len(metadatas) < len(clean_docs):
            metadatas += [{"source": f"doc_{i}"}
                          for i in range(len(metadatas), len(clean_docs))]
        else:
            metadatas = metadatas[:len(clean_docs)]

    ids = [str(uuid.uuid4()) for _ in clean_docs]
    vector_store.add_texts(
        texts=clean_docs,
        metadatas=metadatas,
        ids=ids
    )
    return "knowledge_base_updated"


def retrieve_relevant_chunks(query: str, top_k: int = 3) -> List[Dict]:
    results = vector_store.similarity_search_with_score(query, k=top_k)
    return [{"text": doc.page_content, "metadata": doc.metadata, "score": score} for doc, score in results]


def clear_knowledge_base():
    global vector_store
    try:
        vector_store.delete_collection()
    except Exception as e:
        print(f"删除集合时出错（可忽略）: {e}")
    # 重新创建，确保可用
    vector_store = Chroma(
        embedding_function=embedding_model,
        collection_name="my_knowledge_base",
    )
