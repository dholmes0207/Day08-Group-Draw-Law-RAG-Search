"""
Task 7 — Reranking Module.

Chọn 1 trong các phương pháp:
    - Cross-encoder reranker: Jina Reranker v2 (multilingual) hoặc Qwen3-Reranker
    - MMR (Maximal Marginal Relevance): tự implement
    - RRF (Reciprocal Rank Fusion): tự implement

Nếu dùng MMR hoặc RRF, đảm bảo hiểu và giải thích được cơ chế.
"""

import os
from typing import Optional
import numpy as np
from dotenv import load_dotenv

load_dotenv()
JINA_API_KEY = os.getenv("JINA_API_KEY", "")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Global model cache to avoid reloading
_MODEL = None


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


def cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
    """Tính toán Cosine Similarity giữa 2 vector."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


def rerank_cross_encoder(
    query: str, candidates: list[dict], top_k: int = 5
) -> list[dict]:
    """
    Rerank candidates sử dụng cross-encoder model.
    Nếu có JINA_API_KEY thì gọi Jina API, ngược lại dùng local bi-encoder similarity làm fallback.
    """
    if not candidates:
        return []

    # Option A: Jina Reranker API (nếu có key)
    if JINA_API_KEY and not JINA_API_KEY.startswith("jina_xxx"):
        import requests
        try:
            safe_print(f"Calling Jina Reranker API for {len(candidates)} candidates...")
            response = requests.post(
                "https://api.jina.ai/v1/rerank",
                headers={"Authorization": f"Bearer {JINA_API_KEY}"},
                json={
                    "model": "jina-reranker-v2-base-multilingual",
                    "query": query,
                    "documents": [c["content"] for c in candidates],
                    "top_n": top_k
                },
                timeout=15
            )
            if response.status_code == 200:
                reranked = response.json()["results"]
                return [
                    {**candidates[r["index"]], "score": float(r["relevance_score"])}
                    for r in reranked
                ]
            else:
                safe_print(f"  Jina API returned status code {response.status_code}. Falling back to local.")
        except Exception as e:
            safe_print(f"  Failed to call Jina Reranker API: {e}. Falling back to local.")

    # Option B (Fallback): Local similarity reranking
    # Nếu candidate không có sẵn embedding (ví dụ trong test case), ta sẽ tự embed bằng model local
    model = get_model()
    query_emb = model.encode(query)
    
    reranked_candidates = []
    for c in candidates:
        c_copy = c.copy()
        if "embedding" in c_copy:
            c_emb = np.array(c_copy["embedding"])
        else:
            c_emb = model.encode(c_copy["content"])
        
        c_copy["score"] = cosine_sim(query_emb, c_emb)
        reranked_candidates.append(c_copy)
        
    reranked_candidates.sort(key=lambda x: x["score"], reverse=True)
    return reranked_candidates[:top_k]


def rerank_mmr(
    query_embedding: list[float],
    candidates: list[dict],
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance — chọn candidates vừa relevant vừa diverse.
    MMR = λ * sim(query, doc) - (1-λ) * max(sim(doc, selected_docs))
    """
    if not candidates:
        return []
        
    model = get_model()
    q_emb = np.array(query_embedding)
    
    # Đảm bảo tất cả candidates đều có embeddings
    candidates_with_emb = []
    for c in candidates:
        c_copy = c.copy()
        if "embedding" not in c_copy:
            c_copy["embedding"] = model.encode(c_copy["content"]).tolist()
        candidates_with_emb.append(c_copy)

    selected = []
    remaining = list(range(len(candidates_with_emb)))

    for _ in range(min(top_k, len(candidates_with_emb))):
        best_idx = None
        best_score = float('-inf')

        for idx in remaining:
            # Relevance to query
            relevance = cosine_sim(q_emb, np.array(candidates_with_emb[idx]["embedding"]))

            # Max similarity to already selected
            max_sim_to_selected = 0.0
            for sel_idx in selected:
                sim = cosine_sim(
                    np.array(candidates_with_emb[idx]["embedding"]), 
                    np.array(candidates_with_emb[sel_idx]["embedding"])
                )
                max_sim_to_selected = max(max_sim_to_selected, sim)

            # MMR score
            mmr_score = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        selected.append(best_idx)
        remaining.remove(best_idx)

    return [candidates_with_emb[i] for i in selected]


def rerank_rrf(
    ranked_lists: list[list[dict]], top_k: int = 5, k: int = 60
) -> list[dict]:
    """
    Reciprocal Rank Fusion — gộp kết quả từ nhiều ranker.
    RRF(d) = Σ 1 / (k + rank_r(d))
    """
    rrf_scores = {}  # content -> score
    content_map = {}  # content -> full dict

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, 1):
            key = item["content"]
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            # Giữ lại metadata đầy đủ nhất của item đầu tiên gặp
            if key not in content_map:
                content_map[key] = item

    # Sort by RRF score descending
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for content, score in sorted_items[:top_k]:
        item = content_map[content].copy()
        item["score"] = score
        results.append(item)

    return results


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
    method: str = "cross_encoder",  # "cross_encoder" | "mmr" | "rrf"
) -> list[dict]:
    """
    Unified reranking interface.
    """
    if method == "cross_encoder":
        return rerank_cross_encoder(query, candidates, top_k)
    elif method == "mmr":
        # Embed query để lấy query_embedding
        model = get_model()
        q_emb = model.encode(query).tolist()
        return rerank_mmr(q_emb, candidates, top_k)
    elif method == "rrf":
        # RRF cần truyền ranked_lists. Nếu chỉ truyền candidates đơn, coi như list đơn lẻ
        return rerank_rrf([candidates], top_k)
    else:
        raise ValueError(f"Unknown rerank method: {method}")


if __name__ == "__main__":
    # Test với dummy data
    dummy_candidates = [
        {"content": "Điều 248: Tội tàng trữ trái phép chất ma tuý", "score": 0.8, "metadata": {}},
        {"content": "Nghệ sĩ X bị bắt vì sử dụng ma tuý", "score": 0.7, "metadata": {}},
        {"content": "Hình phạt tù từ 2-7 năm cho tội tàng trữ", "score": 0.6, "metadata": {}},
    ]
    safe_print(f"Reranking for query: 'hình phạt tàng trữ ma tuý'")
    results = rerank("hình phạt tàng trữ ma tuý", dummy_candidates, top_k=2)
    for r in results:
        safe_print(f"[{r['score']:.3f}] {r['content']}")
