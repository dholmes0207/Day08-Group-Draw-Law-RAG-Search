# Bài Tập Nhóm — Search Engine / RAG Chatbot

## Mục Tiêu

Sau khi hoàn thành bài cá nhân, nhóm ngồi lại để xây dựng **1 trong 2 sản phẩm**:

---

## Yêu cầu 1:  Sản phẩm nhóm RAG Chatbot

Xây dựng chatbot trả lời câu hỏi về pháp luật ma tuý và tin tức liên quan.

**Yêu cầu:**
- Giao diện chat (Streamlit / Gradio / Chainlit)
- Trả lời có citation (dựa trên Task 10)
- Hỗ trợ follow-up questions (conversation memory)
- Hiển thị source documents đã dùng

**Stack gợi ý:**
```
Chainlit/Streamlit → Retrieval (Task 9) → Generation (Task 10) → Display
```

---

## Yêu cầu 2: RAG Evaluation Pipeline

Sử dụng **1 trong 3 framework** sau để evaluate pipeline RAG của nhóm:

### Framework lựa chọn

| Framework | Cài đặt | Đặc điểm |
|-----------|---------|-----------|
| [DeepEval](https://github.com/confident-ai/deepeval) | `pip install deepeval` | Nhiều metric built-in, dễ integrate với pytest |
| [RAGAS](https://github.com/explodinggradients/ragas) | `pip install ragas` | Chuẩn industry cho RAG eval, 3 trục chính |
| [TruLens](https://github.com/truera/trulens) | `pip install trulens` | Dashboard UI, feedback functions mạnh |

### Yêu cầu Evaluation

1. **Tạo Golden Dataset** — tối thiểu 15 cặp Q&A (question, expected_answer, expected_context)
2. **Chạy evaluation** trên toàn bộ golden dataset với các metrics sau:
   - **Faithfulness** — câu trả lời có bám đúng context không?
   - **Answer Relevance** — câu trả lời có đúng câu hỏi không?
   - **Context Recall** — retriever có lấy đủ evidence không?
   - **Context Precision** — trong context lấy về, bao nhiêu % thực sự hữu ích?
3. **So sánh A/B** — chạy eval trên ít nhất 2 config khác nhau (ví dụ: có reranking vs không reranking, hoặc hybrid vs dense-only)
4. **Báo cáo** — bảng điểm + phân tích worst performers + đề xuất cải tiến

### Code mẫu — DeepEval

```python
from deepeval import evaluate
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)
from deepeval.test_case import LLMTestCase

# Tạo test cases từ golden dataset
test_cases = []
for item in golden_dataset:
    result = rag_pipeline.generate_with_citation(item["question"])
    test_case = LLMTestCase(
        input=item["question"],
        actual_output=result["answer"],
        expected_output=item["expected_answer"],
        retrieval_context=[c["content"] for c in result["sources"]],
    )
    test_cases.append(test_case)

# Chạy evaluation
metrics = [
    FaithfulnessMetric(threshold=0.7),
    AnswerRelevancyMetric(threshold=0.7),
    ContextualRecallMetric(threshold=0.7),
    ContextualPrecisionMetric(threshold=0.7),
]

results = evaluate(test_cases, metrics)
```

### Code mẫu — RAGAS

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from datasets import Dataset

# Chuẩn bị data
eval_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": [],
}

for item in golden_dataset:
    result = rag_pipeline.generate_with_citation(item["question"])
    eval_data["question"].append(item["question"])
    eval_data["answer"].append(result["answer"])
    eval_data["contexts"].append([c["content"] for c in result["sources"]])
    eval_data["ground_truth"].append(item["expected_answer"])

dataset = Dataset.from_dict(eval_data)

# Chạy evaluation
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
)
print(result.to_pandas())
```

### Code mẫu — TruLens

```python
from trulens.apps.custom import TruCustomApp, instrument
from trulens.core import Feedback
from trulens.providers.openai import OpenAI as TruOpenAI

provider = TruOpenAI()

# Define feedback functions
f_faithfulness = Feedback(provider.groundedness_measure_with_cot_reasons).on_output()
f_relevance = Feedback(provider.relevance).on_input_output()
f_context_relevance = Feedback(provider.context_relevance).on_input()

# Wrap RAG pipeline
tru_rag = TruCustomApp(
    rag_pipeline,
    app_name="DrugLaw_RAG",
    feedbacks=[f_faithfulness, f_relevance, f_context_relevance],
)

# Run evaluation
with tru_rag as recording:
    for item in golden_dataset:
        rag_pipeline.generate_with_citation(item["question"])

# View dashboard
from trulens.dashboard import run_dashboard
run_dashboard()
```

### Deliverable Evaluation

- [ ] File `group_project/evaluation/golden_dataset.json` — 15+ cặp Q&A
- [ ] File `group_project/evaluation/eval_pipeline.py` — script chạy evaluation
- [ ] File `group_project/evaluation/results.md` — bảng điểm + phân tích
- [ ] So sánh A/B ít nhất 2 configs

---

## Yêu Cầu Chung

1. **Tích hợp pipeline** từ bài cá nhân của các thành viên
2. **Demo hoạt động được** trong buổi trình bày (chạy local hoặc deploy)
3. **Evaluation pipeline** chạy được và có báo cáo kết quả
4. **Code push lên repository** chung của nhóm
5. **README** mô tả kiến trúc và phân công (điền bên dưới)

---

## Kiến Trúc Hệ Thống

### 1. Kiến Trúc RAG Chatbot (Yêu cầu 1)
```mermaid
graph TD
    classDef layer fill:#f9f,stroke:#333,stroke-width:2px;
    classDef component fill:#bbf,stroke:#333,stroke-width:1px;

    subgraph UI_Layer ["Tầng Giao Diện (Streamlit / Chainlit)"]
        ChatUI["💬 Chat Interface & Conversation History"]
        SourceUI["📄 Source Documents & Citation Viewer"]
    end

    subgraph RAG_Pipeline ["Tầng Xử Lý RAG Core"]
        Memory["🧠 Conversation Memory (Quản lý ngữ cảnh)"]
        RetPipeline["🔍 Unified Retrieval Pipeline (Task 9)"]
        Rerank["⚡ Jina Rerank & Doc Reordering (Task 7 & 10)"]
        GenPipeline["✍️ Generation (Task 10)"]
    end

    subgraph Data_Layer ["Tầng Dữ Liệu & Indexing"]
        VecStore["📁 Vector Store (Embeddings - Task 4 & 5)"]
        BM25Store["📝 BM25 Index (Lexical - Task 6)"]
        PageIndex["🌐 PageIndex Vectorless Search (Task 8)"]
    end

    ChatUI -->|1. Gửi câu hỏi & Lịch sử| Memory
    Memory -->|2. Query kèm ngữ cảnh| RetPipeline
    
    RetPipeline -->|3a. Semantic Search| VecStore
    RetPipeline -->|3b. Lexical Search| BM25Store
    RetPipeline -->|3c. Fallback Search| PageIndex
    
    RetPipeline -->|4. RRF Merge & Scoring| Rerank
    Rerank -->|5. Context sắp xếp lại (Lost-in-the-Middle)| GenPipeline
    GenPipeline -->|6. Call LLM (GPT-4o-mini)| LLM["🤖 OpenAI API (Fallback Offline)"]
    LLM -->|7. Answer & Citation| ChatUI
    VecStore -.->|Trích xuất nguồn| SourceUI
```

### 2. Kiến Trúc RAG Evaluation (Yêu cầu 2)
```mermaid
graph LR
    Golden["🎯 Golden Dataset (15+ Q&A)"] -->|Input Question| RAGPipeline["⚙️ RAG Pipeline"]
    RAGPipeline -->|Actual Answer & Contexts| EvalFramework["🧪 Eval Framework (DeepEval/Ragas)"]
    Golden -->|Expected Answer & Context| EvalFramework
    
    subgraph Metrics ["Metrics Đánh Giá"]
        Faithfulness["⚖️ Faithfulness"]
        Relevance["🎯 Answer Relevance"]
        Recall["🔍 Context Recall"]
        Precision["📊 Context Precision"]
    end
    
    EvalFramework --> Metrics
    Metrics -->|Xuất kết quả| Report["📄 results.md (A/B Test, Worst Performers)"]
```

---

## Phân Công Công Việc

Dưới đây là phương án phân chia nhiệm vụ tối ưu cho nhóm **4 thành viên** tùy thuộc vào sản phẩm nhóm chọn:

### LỰA CHỌN A: NHÓM XÂY DỰNG RAG CHATBOT (Yêu cầu 1)

| Thành viên | Nhiệm vụ chính | Chi tiết công việc | Trạng thái |
|---|---|---|---|
| **Thành viên 1**<br>*(Team Leader & Integrator)* | **Tích hợp Core RAG & API** | - Gom code cá nhân của các thành viên (Task 1 - 10) về một mối.<br>- Đồng bộ hóa CSDL vector store (`vector_store.json`), chuẩn hóa định dạng dữ liệu đầu vào.<br>- Xử lý chuẩn hóa tiếng Việt (tone-mark normalization) và xử lý lỗi crash Windows console.<br>- Quản lý API Key (.env) và fallback offline. | 🆕 Chưa bắt đầu |
| **Thành viên 2**<br>*(UI/UX Developer)* | **Giao diện Chatbot (Streamlit)** | - Xây dựng giao diện chat hiện đại, responsive bằng Streamlit (hoặc Chainlit/Gradio).<br>- Tạo khung hiển thị lịch sử chat, hộp nhập tin nhắn trực quan.<br>- Tạo component hiển thị nguồn trích dẫn sinh động (hiển thị metadata, tỷ lệ tương đồng).<br>- Hiển thị danh sách các tài liệu gốc đã được sử dụng. | 🆕 Chưa bắt đầu |
| **Thành viên 3**<br>*(Memory & Context Engineer)* | **Hỗ trợ Follow-up & Memory** | - Cấu hình bộ nhớ hội thoại (`conversation memory`) để lưu giữ lịch sử chat trong session.<br>- Viết logic gửi lịch sử kèm câu hỏi mới lên LLM (tái cấu trúc câu hỏi nếu là câu hỏi follow-up).<br>- Điều chỉnh prompt generation để đảm bảo trả lời bám sát lịch sử và context mới. | 🆕 Chưa bắt đầu |
| **Thành viên 4**<br>*(Data & Doc Specialist)* | **Vẽ Sơ Đồ & Viết Tài Liệu** | - Quản lý, kiểm tra tính đúng đắn của toàn bộ dữ liệu Markdown sau khi chuyển đổi.<br>- Vẽ sơ đồ kiến trúc hệ thống, điền thông tin mô tả chi tiết vào README.md.<br>- Hỗ trợ Thành viên 2 chuẩn bị các file preview tài liệu gốc để hiển thị trên UI.<br>- Chuẩn bị slide thuyết trình & quay video demo. | 🆕 Chưa bắt đầu |

---

### LỰA CHỌN B: NHÓM XÂY DỰNG EVALUATION PIPELINE (Yêu cầu 2)

| Thành viên | Nhiệm vụ chính | Chi tiết công việc | Trạng thái |
|---|---|---|---|
| **Thành viên 1**<br>*(Team Leader & Runner)* | **Tích hợp Pipeline & So Sánh A/B** | - Thiết lập và đồng bộ hóa RAG pipeline để chạy được trên 2 cấu hình khác nhau (ví dụ: Config A dùng Reranking, Config B không dùng Reranking).<br>- Viết hàm cấu hình động cho pipeline để dễ dàng chuyển đổi cấu hình lúc eval.<br>- Tích hợp code chạy thử nghiệm và tổng hợp dữ liệu. | 🆕 Chưa bắt đầu |
| **Thành viên 2**<br>*(Golden Dataset Designer)* | **Xây dựng Golden Dataset (15+ Q&A)** | - Biên soạn thủ công bộ câu hỏi vàng gồm **tối thiểu 15 câu** bao phủ 2 mảng: Luật phòng chống ma túy và tin tức nghệ sĩ.<br>- Xác định câu trả lời mong đợi hoàn chỉnh nhất (`expected_answer`).<br>- Định vị chính xác ngữ cảnh chứa thông tin phục vụ trả lời (`expected_context`).<br>- Lưu dữ liệu đạt chuẩn vào `golden_dataset.json`. | 🆕 Chưa bắt đầu |
| **Thành viên 3**<br>*(Eval Engineer)* | **Phát triển Script Evaluation** | - Cài đặt thư viện DeepEval (hoặc RAGAS/TruLens) và thiết lập các metrics đánh giá.<br>- Viết script `eval_pipeline.py` để tự động lặp qua Golden Dataset, gọi RAG pipeline lấy `actual_output` và `retrieval_context`, tạo `LLMTestCase` và chạy đánh giá.<br>- Xuất dữ liệu đánh giá thô ra file log. | 🆕 Chưa bắt đầu |
| **Thành viên 4**<br>*(Analytical Writer)* | **Viết Báo Cáo kết quả (results.md)** | - Thu thập kết quả từ script evaluation để viết báo cáo `results.md`.<br>- Lập bảng điểm chi tiết cho từng metric ở các cấu hình khác nhau, so sánh A/B.<br>- Lọc ra các câu hỏi có điểm số tệ nhất (Worst Performers) để phân tích nguyên nhân (do chunking, do retrieval hay do LLM sinh lỗi).<br>- Đưa ra đề xuất cải tiến và vẽ diagram kiến trúc. | 🆕 Chưa bắt đầu |

---

## Hướng Dẫn Chạy

```bash
# Cài đặt dependencies
pip install -r requirements.txt

# Chạy app
streamlit run app.py
# hoặc
chainlit run app.py
```

---

## Lưu ý: Hãy giữ lại repo này nếu như bạn học track 3 giai đoạn 2, chúng ta sẽ phát triển tiếp dự án lên knowledge graph để khắc phục các câu hỏi hóc búa khi có các câu hỏi khó.
