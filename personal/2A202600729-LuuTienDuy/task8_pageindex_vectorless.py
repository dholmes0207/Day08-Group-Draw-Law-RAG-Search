"""
Task 8 — PageIndex Vectorless RAG.

Đăng ký tài khoản tại: https://pageindex.ai/
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phép RAG mà không cần vector store — sử dụng
structural understanding của document thay vì embedding.

Cài đặt:
    pip install pageindex

Hướng dẫn:
    1. Đăng ký account tại pageindex.ai
    2. Lấy API key
    3. Upload documents
    4. Query sử dụng PageIndex API
"""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

# Thêm thư mục root của dự án vào sys.path để tránh lỗi ModuleNotFoundError
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


def upload_documents():
    """
    Upload toàn bộ tài liệu gốc (PDF) từ data/landing/legal/ lên PageIndex.
    """
    from pageindex import PageIndexClient

    if not PAGEINDEX_API_KEY or "xxx" in PAGEINDEX_API_KEY:
        print("⚠ PAGEINDEX_API_KEY chưa cấu hình hoặc là placeholder trong .env")
        return

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    landing_dir = Path(__file__).parent.parent / "data" / "landing" / "legal"
    
    if landing_dir.exists():
        for file in landing_dir.iterdir():
            if file.suffix.lower() == ".pdf":
                print(f"Uploading {file.name} to PageIndex...")
                try:
                    res = client.submit_document(file_path=str(file))
                    print(f"  ✓ Uploaded: {file.name}, doc_id: {res.get('doc_id')}")
                except Exception as e:
                    print(f"  ✗ Failed to upload {file.name}: {e}")
    else:
        print(f"Thư mục tài liệu gốc không tồn tại: {landing_dir}")


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex.
    Dùng làm fallback khi hybrid search không có kết quả tốt.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': 'pageindex'   # Đánh dấu nguồn retrieval
        }
    """
    from pageindex import PageIndexClient

    if not PAGEINDEX_API_KEY or "xxx" in PAGEINDEX_API_KEY:
        raise ValueError("PAGEINDEX_API_KEY chưa được cấu hình hợp lệ.")

    client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    
    # Lấy danh sách tài liệu
    try:
        docs_res = client.list_documents()
        documents = docs_res.get("documents", [])
    except Exception as e:
        print(f"Lỗi khi list tài liệu từ PageIndex: {e}")
        return []

    results = []
    
    # Truy vấn từng tài liệu và tổng hợp kết quả
    for doc in documents:
        doc_id = doc.get("id")
        if not doc_id:
            continue

        # Kiểm tra trạng thái sẵn sàng
        try:
            if doc.get("status") != "completed":
                continue
        except Exception:
            continue

        try:
            print(f"  -> Gửi truy vấn tới document: {doc.get('name')}...")
            # Submit query
            q_res = client.submit_query(doc_id=doc_id, query=query)
            retrieval_id = q_res.get("retrieval_id")
            if not retrieval_id:
                continue

            # Polling kết quả query hoàn tất
            retries = 15
            retrieval_data = None
            print("     Đang chờ kết quả từ PageIndex Cloud API...", end="", flush=True)
            while retries > 0:
                retrieval_data = client.get_retrieval(retrieval_id=retrieval_id)
                if retrieval_data.get("status") == "completed":
                    print(" [Hoàn tất]")
                    break
                print(".", end="", flush=True)
                time.sleep(2)
                retries -= 1
            if retries == 0:
                print(" [Timeout]")

            if retrieval_data and retrieval_data.get("status") == "completed":
                items_count = 0
                for item in retrieval_data.get("results", []):
                    score = float(item.get("score", 0.8))
                    
                    metadata_list = item.get("metadata", [])
                    source_name = metadata_list[1] if len(metadata_list) > 1 else doc.get("name", "")
                    
                    for content_group in item.get("relevant_contents", []):
                        for c_item in content_group:
                            content_text = c_item.get("relevant_content", "")
                            if not content_text:
                                continue
                            results.append({
                                "content": content_text,
                                "score": score,
                                "metadata": {
                                    "source": source_name,
                                    "doc_id": doc_id,
                                    "section": c_item.get("section_title", "")
                                },
                                "source": "pageindex"
                            })
                            items_count += 1
                print(f"     Tìm thấy {items_count} đoạn văn bản liên quan.")
        except Exception as e:
            print(f"\nLỗi trong quá trình truy vấn doc {doc_id} từ PageIndex: {e}")
            continue

    # Sắp xếp và trả về top_k
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY or "xxx" in PAGEINDEX_API_KEY:
        print("⚠ Hãy set PAGEINDEX_API_KEY trong file .env")
        print("  Đăng ký tại: https://pageindex.ai/")
    else:
        print("Uploading documents...")
        upload_documents()

        print("\nTest query:")
        try:
            results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
            for r in results:
                print(f"[{r['score']:.3f}] {r['content'][:100]}...")
        except Exception as e:
            print(f"Không thể chạy truy vấn: {e}")
