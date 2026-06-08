# DrugLaw AI — Search Engine & RAG Pipeline

Repository này chứa sản phẩm học tập của **Nhóm 3 thành viên** cho bài tập lớn RAG Pipeline. 
Hệ thống là một công cụ tìm kiếm lai (Hybrid Search Engine) kết hợp mô hình tạo câu trả lời thông minh có trích dẫn (RAG Chatbot) về chủ đề **Pháp luật Phòng chống ma túy Việt Nam** và **Tin tức giải trí liên quan**.

---

## 📁 Cấu Trúc Thư Mục Repository

```
sample_repo/
├── README.md               # File này (Báo cáo nhóm, phân công & hướng dẫn chạy)
├── requirements.txt        # Các thư viện python cần cài đặt
├── .env.example            # Bản mẫu cấu hình khóa API (OpenAI, PageIndex, Jina)
├── group/                  # Folder chứa toàn bộ mã nguồn của nhóm (Dùng để chạy Web Demo)
│   ├── app.py              # File chạy ứng dụng Streamlit UI
│   ├── src/                # 10 tasks cá nhân đã được tích hợp thành hệ thống chung
│   │   ├── task1_collect_legal_docs.py
│   │   ├── task2_crawl_news.py
│   │   ├── task3_convert_markdown.py
│   │   ├── task4_chunking_indexing.py
│   │   ├── task5_semantic_search.py
│   │   ├── task6_lexical_search.py
│   │   ├── task7_reranking.py
│   │   ├── task8_pageindex_vectorless.py
│   │   ├── task9_retrieval_pipeline.py
│   │   └── task10_generation.py
│   ├── evaluation/         # Quy trình & báo cáo đánh giá tự động (DeepEval)
│   │   ├── golden_dataset.json
│   │   ├── eval_pipeline.py
│   │   └── results.md
│   └── data/               # Dữ liệu chuẩn hoá để hệ thống truy vấn
│       └── standardized/   # Các file văn bản pháp luật và tin tức định dạng .md
└── personal/               # Thư mục nộp bài cá nhân của các thành viên (chứa 10 files bài tập riêng)
    ├── member_1_A_Data_Engineer/    # (Thành viên tự push các file bài tập cá nhân vào đây)
    ├── member_2_B_RAG_Engineer/     # (Thành viên tự push các file bài tập cá nhân vào đây)
    └── member_3_C_UI_Eval_Engineer/ # (Thành viên tự push các file bài tập cá nhân vào đây)
```

---

## 👥 Bảng Phân Công Nhiệm Vụ

| Thành viên | MSSV | Vai trò chính | Chi tiết nhiệm vụ đảm nhận |
|:---|:---:|:---|:---|
| **Trần Văn Thắng** | 2A202600744 | **Data Engineer** | Thu thập tối thiểu 3 văn bản pháp luật gốc (PDF), viết script crawl 5+ bài báo (Crawl4AI), chuyển đổi dữ liệu sang định dạng Markdown (MarkItDown), chuẩn hóa cấu trúc thư mục dữ liệu đầu vào. (Task 1, 2, 3) |
| **Lưu Tiến Duy** | 2A202600729 | **RAG Pipeline Engineer** | Lập chỉ mục Weaviate, xây dựng module Semantic Search (Vector), Lexical Search (BM25), cấu hình Reranker (RRF & Cross-Encoder), thiết lập logic Fallback sang PageIndex Vectorless và ghép nối thành Pipeline hoàn chỉnh. (Task 4, 5, 6, 7, 8, 9) |
| **Nguyễn Sỹ Minh** | 2A202600749 | **UI & Quality Engineer** | Thiết kế giao diện Web UI Search Engine bằng Streamlit, triển khai module Generation có Citation và Reordering tránh lost-in-the-middle (Task 10), xây dựng tập Golden Dataset (15 Q&A), lập trình eval_pipeline.py sử dụng DeepEval và phân tích báo cáo. |

---

## 📊 Báo Cáo Kết Quả Đánh Giá RAG (DeepEval)

Chất lượng của hệ thống Search Engine đã được đánh giá tự động bằng framework **DeepEval** trên tập **15 câu hỏi** trong Golden Dataset.

### 1. Điểm số trung bình (Mặc định - Có Reranking):
- **Faithfulness** (Độ chính xác thực tế): **0.69 / 1.00** *(Đạt yêu cầu bám sát tài liệu nguồn, tránh ảo tưởng)*
- **Answer Relevancy** (Độ liên quan câu trả lời): **0.83 / 1.00** *(Trả lời đúng trọng tâm câu hỏi)*
- **Context Recall** (Độ bao phủ ngữ cảnh): **0.99 / 1.00** *(Retriever lấy gần như đầy đủ bằng chứng)*
- **Context Precision** (Độ chính xác ngữ cảnh): **0.87 / 1.00** *(Các tài liệu lấy về có độ liên quan rất cao)*

### 2. So sánh A/B giữa 2 cấu hình (Đánh giá trên 5 câu đại diện):
- **Cấu hình A (Có Reranking)**: Context Precision đạt **0.92**, Faithfulness đạt **0.79**.
- **Cấu hình B (Không Reranking - Chỉ dùng RRF)**: Context Precision đạt **0.84**, Faithfulness đạt **0.78**.
- **Kết luận**: Jina Reranking (Cross-Encoder) giúp đẩy các thông tin hữu ích nhất lên trên cùng, cải thiện **+8% độ chính xác ngữ cảnh**, giúp LLM đọc thông tin tốt hơn và tránh bị phân tâm bởi các tài liệu nhiễu.

*Chi tiết báo cáo điểm số từng câu hỏi và phân tích các Worst Performers xem tại file:* [group/evaluation/results.md](group/evaluation/results.md)

---

## 💻 Hướng Dẫn Chạy Web Demo (Group)

### 1. Cài đặt môi trường
Yêu cầu Python từ 3.10 trở lên.
```bash
# Clone repository này về máy
git clone <your-github-repo-url>
cd sample_repo

# Khởi tạo và kích hoạt môi trường ảo
python -m venv .venv
source .venv/bin/activate # Trên Windows dùng: .venv\Scripts\activate

# Cài đặt thư viện
pip install -r requirements.txt
```

### 2. Cấu hình khóa API
Copy file mẫu cấu hình và điền khóa API của bạn vào:
```bash
cp .env.example .env
```
Mở file `.env` và điền:
- `OPENAI_API_KEY`: Bắt buộc để chạy sinh câu trả lời RAG và nhúng Vector.
- `PAGEINDEX_API_KEY`: Bắt buộc để chạy cơ chế Fallback không vector.
- `JINA_API_KEY`: Tùy chọn. Nếu bỏ trống, hệ thống sẽ tự động chuyển sang Reranker cục bộ chạy trên CPU.

### 3. Khởi chạy Lập chỉ mục (Indexing)
Để đưa toàn bộ 11 tài liệu pháp luật và tin tức trong thư mục `group/data/standardized/` vào Weaviate:
```bash
# Cấu hình đường dẫn PYTHONPATH
export PYTHONPATH=$PYTHONPATH:$(pwd)

# Chạy Lập chỉ mục
python group/src/task4_chunking_indexing.py
```
*(Đảm bảo Docker container Weaviate local đang chạy trên máy của bạn tại cổng 8080)*

### 4. Chạy ứng dụng Web UI Streamlit
Khởi chạy giao diện tìm kiếm thông minh:
```bash
streamlit run group/app.py
```
Ứng dụng sẽ tự động mở tại địa chỉ: [http://localhost:8501](http://localhost:8501)

### 5. Chạy đánh giá chất lượng (Evaluation)
Để kiểm tra lại điểm số DeepEval và xuất ra kết quả so sánh:
```bash
python group/evaluation/eval_pipeline.py
```
Báo cáo sẽ được ghi đè vào file `group/evaluation/results.md`.
