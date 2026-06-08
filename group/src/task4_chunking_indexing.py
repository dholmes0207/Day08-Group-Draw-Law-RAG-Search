"""
Task 4 — Chunking & Indexing vào Vector Store.

Hướng dẫn:
    1. Đọc toàn bộ markdown files từ data/standardized/
    2. Chọn 1 chunking strategy (giải thích lý do)
    3. Chọn 1 embedding model (giải thích lý do)
    4. Index vào vector store (Weaviate khuyến cáo)

Chunking options (langchain-text-splitters):
    - RecursiveCharacterTextSplitter: an toàn, phổ biến
    - MarkdownHeaderTextSplitter: tốt cho file có heading
    - SemanticChunker: dùng embedding để tách (nâng cao)

Embedding model options:
    - sentence-transformers/all-MiniLM-L6-v2 (384 dim, nhẹ)
    - BAAI/bge-m3 (1024 dim, multilingual, tốt cho tiếng Việt)
    - OpenAI text-embedding-3-small (1536 dim, API)

Vector store options:
    - Weaviate (khuyến cáo: hỗ trợ hybrid search built-in)
    - ChromaDB (đơn giản, local)
    - FAISS (chỉ dense search)

Cài đặt:
    pip install langchain-text-splitters sentence-transformers weaviate-client
"""

from pathlib import Path

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# TODO: Chọn chunking strategy và giải thích vì sao
CHUNK_SIZE = 1200        # Vì sao chọn 1200? ... Đây là độ dài lý tưởng để chứa trọn vẹn 1 điều luật hoặc 1 đoạn tin tức mà không bị cắt ngang ý nghĩa.
CHUNK_OVERLAP = 200      # Vì sao chọn 200? ... Để đảm bảo thông tin không bị đứt đoạn khi tách chunk.
CHUNKING_METHOD = "recursive"  # chọn recursive vì nó an toàn, phổ biến, và phù hợp với đa dạng loại văn bản mà không cần phụ thuộc vào cấu trúc heading.

# TODO: Chọn embedding model và giải thích
EMBEDDING_MODEL = "text-embedding-3-small"  # Vì sao? text-embedding-3-small của OpenAI hoạt động nhanh, chi phí thấp và hiệu suất cao trong việc embedding tiếng Việt.
EMBEDDING_DIM = 1536

# TODO: Chọn vector store
# Vì sao chọn Weaviate? Weaviate hỗ trợ hybrid search built-in, cho phép kết hợp dense vector search 
# với keyword search, rất hữu ích cho các use case pháp lý và tin tức nơi thông 
# tin cụ thể có thể quan trọng. Ngoài ra, Weaviate có khả năng mở rộng tốt và dễ dàng tích hợp với nhiều framework khác nhau.
VECTOR_STORE = "weaviate"  # "weaviate" | "chromadb" | "faiss"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def load_documents() -> list[dict]:
    """
    Đọc toàn bộ markdown files từ data/standardized/.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str}}
    """
    documents = []
    if not STANDARDIZED_DIR.exists():
        return documents
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        doc_type = "legal" if "legal" in str(md_file) else "news"
        documents.append({
            "content": content,
            "metadata": {"source": md_file.name, "type": doc_type}
        })
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents theo strategy đã chọn.

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["content"])
        for i, chunk_text in enumerate(splits):
            chunks.append({
                "content": chunk_text,
                "metadata": {**doc["metadata"], "chunk_index": i}
            })
    return chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed toàn bộ chunks bằng model đã chọn.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    from openai import OpenAI
    import os
    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "sk-xxx":
        raise ValueError("Vui lòng cấu hình OPENAI_API_KEY trong file .env trước khi chạy!")

    client = OpenAI(api_key=api_key)
    texts = [c["content"] for c in chunks]
    
    # Chia nhỏ thành các batch (ví dụ: 100 chunks / batch) để gọi API hiệu quả
    batch_size = 100
    embeddings = []
    print(f"Embedding {len(texts)} chunks using OpenAI API...")
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        response = client.embeddings.create(
            input=batch_texts,
            model=EMBEDDING_MODEL
        )
        for data in response.data:
            embeddings.append(data.embedding)
            
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb
    return chunks


def get_weaviate_client():
    import os
    import weaviate
    from dotenv import load_dotenv
    load_dotenv()

    weaviate_url = os.getenv("WEAVIATE_URL", "")
    weaviate_key = os.getenv("WEAVIATE_API_KEY", "")
    
    if weaviate_url and "xxx" not in weaviate_url:
        from weaviate.classes.init import Auth
        auth = Auth.api_key(weaviate_key) if weaviate_key else None
        return weaviate.connect_to_weaviate_cloud(
            cluster_url=weaviate_url,
            auth_credentials=auth
        )
    else:
        from weaviate.classes.init import Auth
        dify_weaviate_key = Auth.api_key("WVF5YThaHlkYwhGUSmCRgsX3tD5ngdN8pkih")
        
        for host in ["172.19.0.2", "172.19.0.3", "localhost"]:
            # Try with API key first
            try:
                client = weaviate.connect_to_local(
                    host=host, 
                    port=8080, 
                    grpc_port=50051, 
                    auth_credentials=dify_weaviate_key,
                    skip_init_checks=True
                )
                if client.is_ready():
                    client.close()
                    return weaviate.connect_to_local(
                        host=host, 
                        port=8080, 
                        grpc_port=50051,
                        auth_credentials=dify_weaviate_key
                    )
                client.close()
            except Exception:
                pass
                
            # Try without API key
            try:
                client = weaviate.connect_to_local(
                    host=host, 
                    port=8080, 
                    grpc_port=50051, 
                    skip_init_checks=True
                )
                if client.is_ready():
                    client.close()
                    return weaviate.connect_to_local(
                        host=host, 
                        port=8080, 
                        grpc_port=50051
                    )
                client.close()
            except Exception:
                pass
                
        return weaviate.connect_to_local()


def index_to_vectorstore(chunks: list[dict]):
    """
    Lưu chunks vào vector store đã chọn.
    """
    import weaviate
    from weaviate.classes.config import Configure, Property, DataType

    client = get_weaviate_client()
    try:
        # Delete collection if exists to restart fresh
        if client.collections.exists("DrugLawDocs"):
            client.collections.delete("DrugLawDocs")

        # Create collection
        collection = client.collections.create(
            name="DrugLawDocs",
            vectorizer_config=Configure.Vectorizer.none(),
            properties=[
                Property(name="content", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
                Property(name="doc_type", data_type=DataType.TEXT),
                Property(name="chunk_index", data_type=DataType.INT),
            ]
        )

        # Insert chunks
        with collection.batch.dynamic() as batch:
            for chunk in chunks:
                properties = {
                    "content": chunk["content"],
                    "source": chunk["metadata"].get("source", ""),
                    "doc_type": chunk["metadata"].get("type", ""),
                    "chunk_index": chunk["metadata"].get("chunk_index", 0),
                }
                batch.add_object(
                    properties=properties,
                    vector=chunk["embedding"]
                )
        print(f"Successfully connected and initialized collection. Inserted {len(chunks)} chunks.")
    finally:
        client.close()


def run_pipeline():
    """Chạy toàn bộ pipeline: load → chunk → embed → index."""
    print("=" * 50)
    print("Task 4: Chunking & Indexing")
    print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    print(f"  Vector Store: {VECTOR_STORE}")
    print("=" * 50)

    docs = load_documents()
    print(f"\n✓ Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"✓ Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    print(f"✓ Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    print("✓ Indexed to vector store")


if __name__ == "__main__":
    run_pipeline()
