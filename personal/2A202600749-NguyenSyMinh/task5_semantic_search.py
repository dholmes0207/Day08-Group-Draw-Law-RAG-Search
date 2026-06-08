"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""


import os
os.environ["USE_TF"] = "NO"

from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

_MODEL_CACHE = {}

def get_model():
    if "model" not in _MODEL_CACHE:
        _MODEL_CACHE["model"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _MODEL_CACHE["model"]


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,      # Nội dung chunk
            'score': float,      # Cosine similarity score
            'metadata': dict     # source, doc_type, chunk_index
        }
        Sorted by score descending.
    """
    db_path = Path(__file__).parent.parent / "data" / "chroma_db"
    if not db_path.exists():
        print(f"[WARNING] Vector database directory does not exist: {db_path}")
        return []

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        collection = client.get_collection("druglaw_docs")
    except Exception:
        print("[WARNING] Collection 'druglaw_docs' does not exist.")
        return []

    model = get_model()
    query_embedding = model.encode(query).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    if not results or not results["documents"] or len(results["documents"][0]) == 0:
        return []

    formatted_results = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        # Chuyển đổi distance sang similarity score (khoảng cách nhỏ hơn -> score lớn hơn)
        score = 1.0 / (1.0 + dist)
        formatted_results.append({
            "content": doc,
            "score": float(score),
            "metadata": meta
        })

    # Sắp xếp giảm dần theo score
    formatted_results.sort(key=lambda x: x["score"], reverse=True)
    return formatted_results


if __name__ == "__main__":
    # Test
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
