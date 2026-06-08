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
"""

import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"
VECTOR_STORE_FILE = Path(__file__).parent.parent / "data" / "vector_store.json"


# =============================================================================
# CONFIGURATION — Giải thích lựa chọn của bạn trong comment
# =============================================================================

# Lựa chọn Chunking Strategy:
# Chúng tôi chọn RecursiveCharacterTextSplitter (mặc định) vì cấu trúc tài liệu pháp luật
# và tin tức có các đoạn văn dài có cấu trúc tự nhiên (phân tách bởi dòng mới, dấu chấm).
# Cỡ chunk 500 ký tự (~100-150 từ tiếng Việt) là vừa đủ để chứa ngữ cảnh của một điều luật hoặc một đoạn tin tức,
# tránh việc bị tràn hoặc bị phân mảnh quá mức.
# Overlap 50 ký tự đảm bảo các thông tin chuyển giao giữa hai chunk không bị mất ngữ nghĩa.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
CHUNKING_METHOD = "recursive"

# Lựa chọn Embedding Model:
# Chúng tôi sử dụng sentence-transformers/all-MiniLM-L6-v2 vì đây là model rất nhẹ (khoảng 120MB),
# chạy trên CPU cực nhanh, độ chính xác cao và rất phù hợp cho môi trường học tập, kiểm thử cục bộ.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Lựa chọn Vector Store:
# Để đảm bảo tính độc lập, không yêu cầu thiết lập máy chủ hay docker (tránh các lỗi kết nối mạng/cổng),
# chúng tôi xây dựng một in-memory vector store lưu trực tiếp xuống file JSON cục bộ.
VECTOR_STORE = "local_json"


# =============================================================================
# IMPLEMENTATION
# =============================================================================

def safe_print(msg: str):
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode('ascii', errors='replace').decode('ascii'))


def load_documents() -> list[dict]:
    """
    Đọc toàn bộ markdown files từ data/standardized/.

    Returns:
        List of {'content': str, 'metadata': {'source': str, 'type': str}}
    """
    documents = []
    
    # Iterate through STANDARDIZED_DIR and read .md files
    for md_file in STANDARDIZED_DIR.rglob("*.md"):
        content = md_file.read_text(encoding="utf-8")
        # Determine document type (legal or news)
        doc_type = "legal" if "legal" in str(md_file.parent) else "news"
        documents.append({
            "content": content,
            "metadata": {
                "source": md_file.name,
                "type": doc_type
            }
        })
        
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk documents theo strategy đã chọn.

    Returns:
        List of {'content': str, 'metadata': dict} — mỗi item là 1 chunk
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = []
    for doc in documents:
        splits = splitter.split_text(doc["content"])
        for i, chunk_text in enumerate(splits):
            # Keep original metadata and add chunk_index
            chunks.append({
                "content": chunk_text,
                "metadata": {
                    **doc["metadata"],
                    "chunk_index": i
                }
            })
            
    return chunks


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Embed toàn bộ chunks bằng model đã chọn.

    Returns:
        Mỗi chunk dict được thêm key 'embedding': list[float]
    """
    safe_print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    
    texts = [c["content"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    
    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()
        
    return chunks


def index_to_vectorstore(chunks: list[dict]):
    """
    Lưu chunks vào vector store đã chọn (local JSON file).
    """
    # Write entire list to json file
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
        
    safe_print(f"Indexed {len(chunks)} chunks to {VECTOR_STORE_FILE}")


def run_pipeline():
    """Chạy toàn bộ pipeline: load → chunk → embed → index."""
    safe_print("=" * 50)
    safe_print("Task 4: Chunking & Indexing")
    safe_print(f"  Chunking: {CHUNKING_METHOD} (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    safe_print(f"  Embedding: {EMBEDDING_MODEL} (dim={EMBEDDING_DIM})")
    safe_print(f"  Vector Store: {VECTOR_STORE}")
    safe_print("=" * 50)

    docs = load_documents()
    safe_print(f"\n[OK] Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    safe_print(f"[OK] Created {len(chunks)} chunks")

    chunks = embed_chunks(chunks)
    safe_print(f"[OK] Embedded {len(chunks)} chunks")

    index_to_vectorstore(chunks)
    safe_print("[OK] Indexed to vector store")


if __name__ == "__main__":
    run_pipeline()
