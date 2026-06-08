"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25

BM25 hoạt động thế nào: .
    - Term Frequency (TF): từ xuất hiện nhiều trong document → điểm cao
    - Inverse Document Frequency (IDF): từ hiếm → quan trọng hơn
    - Document length normalization: document dài không bị ưu tiên quá mức
    - Formula: score(q,d) = Σ IDF(qi) * (tf(qi,d) * (k1+1)) / (tf(qi,d) + k1*(1-b+b*|d|/avgdl))
    - k1=1.5 (term saturation), b=0.75 (length normalization)
"""

import sys
from pathlib import Path

# Thêm thư mục root của dự án vào sys.path để tránh lỗi ModuleNotFoundError
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load corpus từ data/standardized/ hoặc từ vector store
CORPUS: list[dict] = []  # List of {'content': str, 'metadata': dict}
_bm25_instance = None


def get_bm25_index():
    global _bm25_instance, CORPUS
    if _bm25_instance is not None:
        return _bm25_instance

    # Thử lấy corpus từ Weaviate trước để đồng bộ với các chunks đã index
    try:
        from src.task4_chunking_indexing import get_weaviate_client
        client = get_weaviate_client()
        if client.collections.exists("DrugLawDocs"):
            collection = client.collections.get("DrugLawDocs")
            objects = collection.query.fetch_objects(limit=10000).objects
            for obj in objects:
                CORPUS.append({
                    "content": obj.properties.get("content", ""),
                    "metadata": {
                        "source": obj.properties.get("source", ""),
                        "type": obj.properties.get("doc_type", ""),
                        "chunk_index": obj.properties.get("chunk_index", 0)
                    }
                })
            client.close()
    except Exception as e:
        print(f"Lưu ý: Không thể tải corpus từ Weaviate ({e}). Sử dụng file cục bộ làm fallback...")

    # Nếu Weaviate rỗng hoặc lỗi, fallback load từ file markdown cục bộ
    if not CORPUS:
        try:
            from src.task4_chunking_indexing import load_documents, chunk_documents
            docs = load_documents()
            CORPUS = chunk_documents(docs)
        except Exception as e:
            print(f"Lỗi khi load tài liệu cục bộ làm fallback: {e}")

    # Nếu vẫn rỗng (trong trường hợp test sạch chưa có data), tạo dummy corpus để tránh lỗi crash
    if not CORPUS:
        CORPUS = [{
            "content": "đây là văn bản mẫu chứa từ khóa ma tuý và chất cấm dùng để test",
            "metadata": {"source": "dummy.md", "type": "legal", "chunk_index": 0}
        }]

    from rank_bm25 import BM25Okapi
    tokenized_corpus = [doc["content"].lower().split() for doc in CORPUS]
    _bm25_instance = BM25Okapi(tokenized_corpus)
    return _bm25_instance


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    from rank_bm25 import BM25Okapi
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
    bm25 = get_bm25_index()
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    results = []
    for idx, score in enumerate(scores):
        results.append({
            "content": CORPUS[idx]["content"],
            "score": float(score),
            "metadata": CORPUS[idx]["metadata"]
        })

    # Sắp xếp giảm dần theo score
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    # Test
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
