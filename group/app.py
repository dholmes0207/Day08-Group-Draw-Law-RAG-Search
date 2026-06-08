import os
import sys
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# Thêm thư mục root của dự án vào sys.path để tránh lỗi ModuleNotFoundError
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv()

# Import các modules từ src
from src.task5_semantic_search import semantic_search
from src.task6_lexical_search import lexical_search
from src.task7_reranking import rerank
from src.task8_pageindex_vectorless import pageindex_search
from src.task9_retrieval_pipeline import retrieve
from src.task10_generation import generate_with_citation, reorder_for_llm, format_context

# Cấu hình giao diện Streamlit run app.py
st.set_page_config(
    page_title="DrugLaw AI — Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS để giao diện trông cực kỳ premium (Dark/Modern theme)
st.markdown("""
<style>
    /* Tổng thể và màu sắc */
    :root {
        --primary-gradient: linear-gradient(135deg, #7F00FF 0%, #E100FF 100%);
        --card-bg: #1E1E2E;
        --sidebar-bg: #11111B;
        --accent-color: #A374F9;
        --text-muted: #A5A5B5;
    }
    
    .stApp {
        background-color: #0E0E17;
        color: #F3F3F7;
    }
    
    /* Header Gradient */
    .title-container {
        padding: 2rem 0;
        text-align: center;
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .title-container h1 {
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    .subtitle {
        color: var(--text-muted);
        text-align: center;
        font-size: 1.1rem;
        margin-top: -1.5rem;
        margin-bottom: 2.5rem;
    }
    
    /* Search Box styling */
    div[data-baseweb="input"] {
        border-radius: 24px !important;
        border: 2px solid #313244 !important;
        background-color: #181825 !important;
        transition: all 0.3s ease;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #A374F9 !important;
        box-shadow: 0 0 12px rgba(163, 116, 249, 0.4) !important;
    }
    
    /* Buttons */
    div.stButton > button {
        background: var(--primary-gradient) !important;
        color: white !important;
        border: none !important;
        border-radius: 20px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(225, 0, 255, 0.2) !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(225, 0, 255, 0.4) !important;
    }
    
    /* Cards cho Search Results */
    .result-card {
        background-color: #181825;
        border: 1px solid #313244;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        transition: all 0.2s ease;
    }
    .result-card:hover {
        border-color: #45475A;
        transform: translateX(4px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    
    /* Badge styling */
    .badge-score {
        background-color: #2e1f4d;
        color: #cba6f7;
        border: 1px solid #cba6f7;
        border-radius: 12px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 700;
        display: inline-block;
        margin-right: 0.5rem;
    }
    
    .badge-source {
        background-color: #1e2d2f;
        color: #94e2d5;
        border: 1px solid #94e2d5;
        border-radius: 12px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 0.5rem;
    }
    
    .badge-type {
        background-color: #3f2d21;
        color: #f9e2af;
        border: 1px solid #f9e2af;
        border-radius: 12px;
        padding: 0.2rem 0.6rem;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    
    /* AI Generated Answer section */
    .ai-answer-box {
        background: linear-gradient(135deg, #1e1e2e 0%, #11111b 100%);
        border: 1px solid #a374f9;
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 2rem;
        box-shadow: 0 8px 30px rgba(163, 116, 249, 0.1);
    }
    
    .ai-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #cba6f7;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    /* Highlight text */
    .highlight {
        background-color: rgba(249, 226, 175, 0.2);
        color: #f9e2af;
        padding: 0.1rem 0.3rem;
        border-radius: 4px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Title và phụ đề
st.markdown("<div class='title-container'><h1>DrugLaw AI Search</h1></div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Hệ thống tìm kiếm thông minh & RAG về Luật phòng chống ma tuý và Tin tức giải trí</div>", unsafe_allow_html=True)

# Cấu hình sidebar
st.sidebar.markdown("### ⚙️ CẤU HÌNH PIPELINE")

# Lọc nguồn dữ liệu
doc_filter = st.sidebar.multiselect(
    "Bộ lọc tài liệu:",
    options=["Pháp luật", "Tin tức"],
    default=["Pháp luật", "Tin tức"]
)

# Chọn thuật toán tìm kiếm research
search_mode = st.sidebar.selectbox(
    "Thuật toán tìm kiếm (Search Mode):",
    options=["Hybrid Search (Mặc định)", "Dense Search (Semantic)", "Lexical Search (BM25)", "PageIndex Vectorless"]
)

# Advanced parameters
st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ THAM SỐ CHI TIẾT")

top_k = st.sidebar.slider("Số lượng kết quả (Top K):", min_value=1, max_value=10, value=5)
score_threshold = st.sidebar.slider("Ngưỡng điểm tương đồng (Score Threshold):", min_value=0.0, max_value=1.0, value=0.3, step=0.05)

use_reranking = True
if search_mode == "Hybrid Search (Mặc định)":
    use_reranking = st.sidebar.checkbox("Sử dụng Reranker (Jina AI)", value=True)
else:
    use_reranking = False

# Sidebar info
st.sidebar.markdown("---")
st.sidebar.markdown("""
### 👥 THÀNH VIÊN NHÓM (Option A):
1. **Nguyễn Văn A** — Data Engineer
2. **Trần Thị B** — RAG Pipeline Engineer
3. **Lê Văn C** — UI & Evaluation Engineer
""")

# Hộp tìm kiếm chính
query = st.text_input("Nhập câu hỏi hoặc từ khóa cần tìm kiếm...", placeholder="Ví dụ: Hình phạt cho tội tàng trữ ma túy là gì? Hoặc: Nghệ sĩ nào bị bắt năm 2024?")

# Xử lý tìm kiếm khi nhấn Enter hoặc bấm nút Search
if query:
    st.write("") # Tạo khoảng trống
    
    # Tạo layout 2 cột: Trái hiển thị tóm tắt AI (RAG), Phải hiển thị kết quả Search Engine
    col_left, col_right = st.columns([4, 3])
    
    # Chạy các hàm tương ứng dựa trên cấu hình chọn lựa
    with st.spinner("Đang truy vấn hệ thống dữ liệu..."):
        try:
            results = []
            retrieval_method = "hybrid"
            
            # Thực hiện tìm kiếm
            if search_mode == "Hybrid Search (Mặc định)":
                results = retrieve(query, top_k=top_k, score_threshold=score_threshold, use_reranking=use_reranking)
                retrieval_method = "hybrid"
            elif search_mode == "Dense Search (Semantic)":
                results = semantic_search(query, top_k=top_k)
                retrieval_method = "dense"
            elif search_mode == "Lexical Search (BM25)":
                results = lexical_search(query, top_k=top_k)
                retrieval_method = "lexical"
            elif search_mode == "PageIndex Vectorless":
                results = pageindex_search(query, top_k=top_k)
                retrieval_method = "pageindex"

            # Áp dụng bộ lọc tài liệu theo UI chọn
            filtered_results = []
            for r in results:
                # Xác định nguồn là pháp luật hay tin tức
                doc_type = r.get("metadata", {}).get("type", "")
                if doc_type == "legal" and "Pháp luật" in doc_filter:
                    filtered_results.append(r)
                elif doc_type == "news" and "Tin tức" in doc_filter:
                    filtered_results.append(r)
                elif doc_type == "unknown" or doc_type == "":
                    # PageIndex or other fallback might not have type, show if no filter or both
                    filtered_results.append(r)

            # --- CỘT TRÁI: AI ANSWER (RAG) ---
            with col_left:
                st.markdown("<div class='ai-header'>✨ TÓM TẮT THÔNG MINH (AI ANSWER)</div>", unsafe_allow_html=True)
                
                # Gọi LLM sinh câu trả lời dựa trên context lọc được
                if filtered_results:
                    reordered_chunks = reorder_for_llm(filtered_results)
                    context_str = format_context(reordered_chunks)
                    
                    # Gọi LLM bằng API
                    from openai import OpenAI
                    api_key = os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        st.error("Cấu hình OPENAI_API_KEY thiếu trong file .env!")
                    else:
                        client = OpenAI(api_key=api_key)
                        SYSTEM_PROMPT = """Answer the following question comprehensively in Vietnamese.
For every statement of fact or claim, immediately insert a citation in brackets linking to the specific source (e.g., [Luật Phòng chống ma tuý 2021] or [article_04.md]).
If the information is not explicitly stated in the provided context, state 'Tôi không thể xác minh thông tin này từ nguồn hiện có' rather than guessing.
Rules:
- Only use information from the provided context
- Every factual claim MUST have a citation
- If context is insufficient, say so clearly"""
                        
                        user_message = f"Context:\n{context_str}\n\n---\n\nQuestion: {query}"
                        
                        response = client.chat.completions.create(
                            model="gpt-4o-mini",
                            messages=[
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_message}
                            ],
                            temperature=0.3,
                        )
                        
                        answer = response.choices[0].message.content
                        st.markdown(f"<div class='ai-answer-box'>{answer}</div>", unsafe_allow_html=True)
                else:
                    st.warning("Không tìm thấy kết quả tìm kiếm nào đủ tốt để sinh câu trả lời AI.")

            # --- CỘT PHẢI: SEARCH ENGINE RESULTS ---
            with col_right:
                st.markdown(f"#### 🔍 KẾT QUẢ TÌM KIẾM ({len(filtered_results)})")
                
                if not filtered_results:
                    st.info("Không tìm thấy kết quả nào phù hợp với bộ lọc và ngưỡng điểm tương đồng.")
                else:
                    for i, r in enumerate(filtered_results, 1):
                        score = r.get("score", 0.0)
                        content_snippet = r.get("content", "")
                        metadata = r.get("metadata", {})
                        source_file = metadata.get("source", "N/A")
                        doc_type = metadata.get("type", "legal")
                        source_tag = "Legal Doc" if doc_type == "legal" else "News Article"
                        
                        # Làm nổi bật các từ khóa truy vấn trong snippet
                        words = query.split()
                        highlighted_snippet = content_snippet
                        for word in words:
                            if len(word) > 2: # Lọc từ quá ngắn
                                import re
                                highlighted_snippet = re.sub(
                                    f"({re.escape(word)})", 
                                    r"<span class='highlight'>\1</span>", 
                                    highlighted_snippet, 
                                    flags=re.IGNORECASE
                                )

                        st.markdown(f"""
                        <div class='result-card'>
                            <div style='margin-bottom: 0.8rem;'>
                                <span class='badge-score'>Score: {score:.3f}</span>
                                <span class='badge-source'>{source_file}</span>
                                <span class='badge-type'>{source_tag}</span>
                            </div>
                            <div style='font-size: 0.95rem; line-height: 1.5; color: #CDD6F4;'>
                                ... {highlighted_snippet[:400]} ...
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
        except Exception as e:
            st.error(f"Đã xảy ra lỗi khi truy vấn hệ thống: {e}")
else:
    st.info("Nhập câu hỏi tìm kiếm phía trên để bắt đầu truy vấn.")
