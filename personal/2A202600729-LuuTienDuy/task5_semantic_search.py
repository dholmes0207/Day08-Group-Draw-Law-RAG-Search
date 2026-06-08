"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.

Yêu cầu:
    - Input: query string + top_k
    - Output: danh sách chunks có score, sorted descending
    - Phải tương thích với embedding model và vector store ở Task 4
"""

import sys
from pathlib import Path

# Thêm thư mục root của dự án vào sys.path để tránh lỗi ModuleNotFoundError
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
    import os
    from openai import OpenAI
    from dotenv import load_dotenv
    from weaviate.classes.query import MetadataQuery
    from src.task4_chunking_indexing import get_weaviate_client, EMBEDDING_MODEL
    
    load_dotenv()
    
    # 1. Embed query using OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "sk-xxx":
        raise ValueError("Vui lòng cấu hình OPENAI_API_KEY trong file .env trước khi chạy!")
        
    openai_client = OpenAI(api_key=api_key)
    response = openai_client.embeddings.create(
        input=query,
        model=EMBEDDING_MODEL
    )
    query_embedding = response.data[0].embedding
    
    # 2. Connect to Weaviate
    client = get_weaviate_client()
    try:
        collection = client.collections.get("DrugLawDocs")
        results = collection.query.near_vector(
            near_vector=query_embedding,
            limit=top_k,
            return_metadata=MetadataQuery(distance=True)
        )
        
        # 3. Format results
        output = []
        for obj in results.objects:
            distance = obj.metadata.distance if obj.metadata.distance is not None else 0.0
            similarity = 1.0 - distance
            
            output.append({
                "content": obj.properties.get("content", ""),
                "score": similarity,
                "metadata": {
                    "source": obj.properties.get("source", ""),
                    "type": obj.properties.get("doc_type", ""),
                    "chunk_index": obj.properties.get("chunk_index", 0)
                }
            })
        
        output.sort(key=lambda x: x["score"], reverse=True)
        return output
    finally:
        client.close()


if __name__ == "__main__":
    # Test
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        print(f"[{r['score']:.3f}] {r['content'][:100]}...")
