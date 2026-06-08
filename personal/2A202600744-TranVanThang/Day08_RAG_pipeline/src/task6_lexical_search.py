"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25. Nếu dùng phương pháp khác (TF-IDF, Elasticsearch,
Weaviate BM25 built-in), hãy giải thích cơ chế trong buổi demo → +5 bonus.

Cài đặt:
    pip install rank-bm25
"""

import json
from pathlib import Path
from rank_bm25 import BM25Okapi

VECTOR_STORE_FILE = Path(__file__).parent.parent / "data" / "vector_store.json"
CORPUS: list[dict] = []
_BM25_INDEX = None


def safe_print(msg: str):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', errors='replace').decode('ascii'))


def normalize_vietnamese(text: str) -> str:
    """Chuẩn hóa vị trí đặt dấu thanh tiếng Việt để tránh lệch khớp từ khóa."""
    text = text.lower()
    text = text.replace("tuý", "túy")
    text = text.replace("hoà", "hòa")
    text = text.replace("oá", "óa")
    text = text.replace("uỷ", "ủy")
    return text


def get_bm25_index():
    """Tải corpus và xây dựng BM25 index nếu chưa có."""
    global CORPUS, _BM25_INDEX
    if _BM25_INDEX is None:
        if not CORPUS:
            if VECTOR_STORE_FILE.exists():
                with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
                    CORPUS = json.load(f)
            else:
                CORPUS = []
        
        if CORPUS:
            _BM25_INDEX = build_bm25_index(CORPUS)
            
    return _BM25_INDEX


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.

    Args:
        corpus: List of {'content': str, 'metadata': dict}
    """
    # Tokenize corpus sau khi chuẩn hóa tiếng Việt
    tokenized_corpus = [normalize_vietnamese(doc["content"]).split() for doc in corpus]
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
    global CORPUS
    bm25 = get_bm25_index()
    if not bm25 or not CORPUS:
        return []

    # Tokenize query sau khi chuẩn hóa
    tokenized_query = normalize_vietnamese(query).split()
    scores = bm25.get_scores(tokenized_query)

    results = []
    for idx, score in enumerate(scores):
        # Chúng tôi chỉ lấy các kết quả có score > 0 (tức là có khớp từ khóa)
        if score > 0:
            results.append({
                "content": CORPUS[idx]["content"],
                "score": float(score),
                "metadata": CORPUS[idx].get("metadata", {}).copy()
            })

    # Sắp xếp giảm dần theo điểm BM25
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    # Test
    query_test = "Điều 248 tàng trữ trái phép chất ma tuý"
    safe_print(f"Query: '{query_test}'")
    results = lexical_search(query_test, top_k=5)
    for r in results:
        safe_print(f"[{r['score']:.3f}] {r['content'][:150]}...")
