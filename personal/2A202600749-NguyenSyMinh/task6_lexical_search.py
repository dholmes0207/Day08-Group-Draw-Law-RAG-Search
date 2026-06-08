"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào:
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)
"""

from pathlib import Path
from rank_bm25 import BM25Okapi

CORPUS: list[dict] = []  # List of {'content': str, 'metadata': dict}
bm25_index = None


def initialize_bm25():
    """Tải corpus từ ChromaDB và khởi tạo BM25 index."""
    global CORPUS, bm25_index
    if bm25_index is not None:
        return

    import chromadb
    db_path = Path(__file__).parent.parent / "data" / "chroma_db"
    if not db_path.exists():
        print(f"[WARNING] ChromaDB directory does not exist: {db_path}")
        return

    client = chromadb.PersistentClient(path=str(db_path))
    try:
        collection = client.get_collection("druglaw_docs")
    except Exception:
        print("[WARNING] Collection 'druglaw_docs' does not exist.")
        return

    results = collection.get(include=["documents", "metadatas"])
    if not results or not results["documents"]:
        print("[WARNING] No documents found in ChromaDB.")
        return

    CORPUS = [
        {"content": doc, "metadata": meta}
        for doc, meta in zip(results["documents"], results["metadatas"])
    ]
    bm25_index = build_bm25_index(CORPUS)


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
        Sorted by score descending.
    """
    initialize_bm25()
    if bm25_index is None or not CORPUS:
        return []

    tokenized_query = query.lower().split()
    scores = bm25_index.get_scores(tokenized_query)

    results_with_scores = []
    for idx, score in enumerate(scores):
        if score > 0:
            results_with_scores.append((score, idx))

    # Sắp xếp giảm dần theo score
    results_with_scores.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, idx in results_with_scores[:top_k]:
        results.append({
            "content": CORPUS[idx]["content"],
            "score": float(score),
            "metadata": CORPUS[idx]["metadata"]
        })
    return results


if __name__ == "__main__":
    # Test
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
