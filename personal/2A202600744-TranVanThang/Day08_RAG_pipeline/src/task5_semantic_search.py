"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

import json
from pathlib import Path
import numpy as np

VECTOR_STORE_FILE = Path(__file__).parent.parent / "data" / "vector_store.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Global cache for model and chunks to prevent reloading
_MODEL = None
_CHUNKS = None


def safe_print(msg: str):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', errors='replace').decode('ascii'))


def get_model():
    """Tải và cache embedding model."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _MODEL


def get_chunks() -> list[dict]:
    """Tải và cache chunks từ file JSON vector store."""
    global _CHUNKS
    if _CHUNKS is None:
        if not VECTOR_STORE_FILE.exists():
            safe_print(f"⚠ Không tìm thấy file vector store tại: {VECTOR_STORE_FILE}")
            return []
        with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
            _CHUNKS = json.load(f)
    return _CHUNKS


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Tính toán Cosine Similarity giữa 2 vector."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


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
    chunks = get_chunks()
    if not chunks:
        return []

    # 1. Embed query
    model = get_model()
    query_vector = model.encode(query)
    query_vector = np.array(query_vector)

    # 2. Compute similarity for all chunks
    results = []
    for chunk in chunks:
        if "embedding" not in chunk:
            continue
        chunk_vector = np.array(chunk["embedding"])
        score = cosine_similarity(query_vector, chunk_vector)
        
        # Clean metadata by removing the embedding vector itself from metadata
        metadata = chunk.get("metadata", {}).copy()
        
        results.append({
            "content": chunk["content"],
            "score": score,
            "metadata": metadata
        })

    # 3. Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    # 4. Return top_k
    return results[:top_k]


if __name__ == "__main__":
    # Test
    query_test = "hình phạt cho tội tàng trữ ma tuý"
    safe_print(f"Query: '{query_test}'")
    results = semantic_search(query_test, top_k=5)
    for r in results:
        safe_print(f"[{r['score']:.3f}] {r['content'][:150]}...")
