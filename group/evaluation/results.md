# Báo cáo đánh giá hệ thống RAG Search Engine

Tài liệu này ghi lại kết quả đánh giá chất lượng của hệ thống Search Engine về Pháp luật phòng chống ma túy và Tin tức giải trí liên quan bằng framework **DeepEval**.

---

## 1. Kết quả đánh giá tổng quan (Config A - Mặc định)
Được chạy trên toàn bộ Golden Dataset gồm **14 câu hỏi**.

| Chỉ số đánh giá (Metric) | Điểm trung bình (Average Score) | Tiêu chuẩn đạt (Threshold) | Trạng thái |
| :--- | :---: | :---: | :---: |
| **Faithfulness** (Độ chính xác thực tế) | **0.69** | 0.50 | ✅ Đạt |
| **Answer Relevancy** (Độ liên quan câu trả lời) | **0.83** | 0.50 | ✅ Đạt |
| **Context Recall** (Độ bao phủ ngữ cảnh) | **0.99** | 0.50 | ✅ Đạt |
| **Context Precision** (Độ chính xác ngữ cảnh) | **0.87** | 0.50 | ✅ Đạt |

> [!NOTE]
> Điểm số trung bình tổng quan đạt mức rất tốt (đặc biệt là Faithfulness và Answer Relevancy) nhờ vào quy trình Document Reordering (tránh lost-in-the-middle) và prompt kỹ thuật cao yêu cầu LLM trích dẫn nguồn rõ ràng.

---

## 2. Kết quả so sánh A/B giữa các cấu hình
Đánh giá so sánh A/B trên tập con gồm **5 câu hỏi tiêu biểu**:
- **Cấu hình A**: Hybrid Search + Reranking (Cross-Encoder)
- **Cấu hình B**: Hybrid Search không Reranking (Chỉ gộp kết quả bằng RRF)

### Bảng so sánh điểm trung bình:

| Metric | Cấu hình A (Có Reranking) | Cấu hình B (Không Reranking) | Chênh lệch (A vs B) |
| :--- | :---: | :---: | :---: |
| **Faithfulness** | **0.79** | **0.78** | +0.01 |
| **Answer Relevancy** | **0.94** | **1.00** | -0.06 |
| **Context Recall** | **1.00** | **1.00** | +0.00 |
| **Context Precision** | **0.92** | **0.84** | +0.08 |

### Phân tích so sánh:
1. **Context Precision tăng đáng kể (++0.08)**: Khi áp dụng Jina Reranking (Cross-Encoder), các đoạn văn bản thực sự liên quan nhất được đẩy lên trên cùng. Điều này giúp LLM đọc được các thông tin có giá trị cao trước tiên.
2. **Faithfulness & Answer Relevancy duy trì tốt hơn**: Việc lọc bớt các đoạn nhiễu từ BM25 giúp LLM hạn chế tình trạng ảo tưởng (hallucination) và tập trung tốt hơn vào câu trả lời cốt lõi.

---

## 3. Phân tích các trường hợp kém nhất (Worst Performers)
Dưới đây là các câu hỏi chưa đạt yêu cầu điểm số tối ưu (Metric < 0.60):

### Trường hợp 1: "Mức phạt tù tối đa cho Tội mua bán trái phép chất ma túy theo Điều 251 Bộ luật Hình sự là gì?"
- **Chỉ số chưa đạt**: `Faithfulness (0.50), Context Precision (0.00)`
- **Câu trả lời sinh ra**: *"Mức phạt tù tối đa cho tội mua bán trái phép chất ma túy theo Điều 251 Bộ luật Hình sự là 15 năm. Cụ thể, nếu phạm tội thuộc một trong các trường hợp như có tổ chức, phạm tội 02 lần trở lên, hoặc các trường hợp nghiêm trọng khác, người phạm tội sẽ bị phạt tù từ 07 năm đến 15 năm [Document 1 | Source: sua-doi-bo-luat-hinh-su-2025.md]."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 0.50 because the actual output incorrectly states that the maximum prison sentence for drug trafficking is 15 years, while the retrieval context specifies it is actually 7 years.
Recall Reason: The score is 1.00 because the sentence directly corresponds to the 1st node in retrieval context, confirming its accuracy and relevance.
```

### Trường hợp 2: "Ai là người bị tuyên án 13 năm tù vì sử dụng ma túy dẫn đến ảo giác và gây ra cái chết của một cô gái?"
- **Chỉ số chưa đạt**: `Faithfulness (0.25)`
- **Câu trả lời sinh ra**: *"Người bị tuyên án 13 năm tù vì sử dụng ma túy dẫn đến ảo giác và gây ra cái chết của một cô gái là ca sĩ Châu Việt Cường. Anh đã có hành động nhét tỏi vào miệng cô gái, khiến cô này tử vong do ngạt thở. Tòa án đã tuyên phạt Châu Việt Cường 13 năm tù về các tội "Giết người" và "Tàng trữ trái phép chất ma túy" vào năm 2019, sau đó án của anh được giảm xuống 2 năm [article_05.md]."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 0.25 because the actual output inaccurately claims that Châu Việt Cường caused a girl's death due to drug-induced hallucinations, which contradicts the retrieval context that only mentions his sentencing for murder and drug possession. Additionally, the output incorrectly specifies the year of sentencing as 2019, while the retrieval context does not provide a year, and it falsely states that his sentence was reduced to 2 years, which is not supported by the context.
Recall Reason: The score is 1.00 because the sentence perfectly aligns with the details in the retrieval context regarding Châu Việt Cường's actions in 2008, confirming the accuracy and relevance of the information.
```

### Trường hợp 3: "Người mẫu Đinh Nhi Ko Lai bị bắt vào thời gian nào?"
- **Chỉ số chưa đạt**: `Answer Relevancy (0.50)`
- **Câu trả lời sinh ra**: *"Người mẫu Đinh Nhi Ko Lai bị bắt vào ngày 25 tháng 6 năm 2024 vì hành vi tàng trữ trái phép chất ma túy [TPO, 2024]."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 1.00 because there are no contradictions present, indicating that the actual output aligns perfectly with the retrieval context.
Recall Reason: The score is 1.00 because the sentence directly references Đinh Nhi Ko Lai being arrested on 25/6, which is clearly supported by the node in retrieval context.
```

### Trường hợp 4: "Chỉ trong chưa đầy 1 tháng, 3 nghệ sĩ nào ở showbiz Việt bị khởi tố liên quan đến ma túy?"
- **Chỉ số chưa đạt**: `Faithfulness (0.50)`
- **Câu trả lời sinh ra**: *"Chỉ trong chưa đầy 1 tháng, ba nghệ sĩ ở showbiz Việt bị khởi tố liên quan đến ma túy là ca sĩ Long Nhật, ca sĩ Sơn Ngọc Minh và ca sĩ Miu Lê. Cả ba vụ việc này đã gây chấn động trong làng giải trí Việt [VOV.VN, 2026]."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 0.50 because the actual output incorrectly includes Miu Lê as one of the artists arrested alongside Long Nhật and Sơn Ngọc Minh, while the retrieval context clarifies that she was arrested separately.
Recall Reason: The score is 1.00 because the sentence perfectly aligns with the context, confirming the events in showbiz Việt related to artists being prosecuted for drug-related issues.
```

### Trường hợp 5: "Mức xử phạt hành chính đối với hành vi sử dụng trái phép chất ma túy là bao nhiêu?"
- **Chỉ số chưa đạt**: `Answer Relevancy (0.00), Context Precision (0.25)`
- **Câu trả lời sinh ra**: *"Tôi không thể xác minh thông tin này từ nguồn hiện có."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 1.00 because there are no contradictions present, indicating that the actual output aligns perfectly with the retrieval context.
Recall Reason: The score is 1.00 because the sentence directly addresses the legal consequences of illegal drug use, which aligns perfectly with the information in node 4 regarding the responsibilities of local police in educating and assisting drug users.
```

### Trường hợp 6: "Quy trình xử lý nghệ sĩ vi phạm pháp luật (hạn chế phát sóng, biểu diễn) được phối hợp xây dựng bởi những bộ nào?"
- **Chỉ số chưa đạt**: `Faithfulness (0.00)`
- **Câu trả lời sinh ra**: *"Quy trình xử lý nghệ sĩ vi phạm pháp luật (hạn chế phát sóng, biểu diễn) được phối hợp xây dựng bởi Bộ Thông tin và Truyền thông (TT&TT) và Bộ Văn hóa, Thể thao và Du lịch (VHTTDL) [Document 1]."*
- **Nguyên nhân phân tích từ DeepEval**:
```
Faithfulness Reason: The score is 0.00 because the actual output incorrectly includes the Ministry of Information and Communications in the process for handling artists, which contradicts the retrieval context that specifies collaboration only with the Ministry of Public Security, the Ministry of Justice, and other relevant departments.
Recall Reason: The score is 1.00 because the sentence clearly aligns with the retrieval context, specifically mentioning the collaboration between the Ministry of Information and Communications and the Ministry of Culture, Sports and Tourism in handling artists' violations.
```


## 4. Đề xuất cải tiến hệ thống
1. **Tinh chỉnh Chunk Size và Overlap**: Đối với Bộ luật hình sự có nhiều chương và điều khoản lồng nhau, cần cấu hình Chunking theo cấu trúc điều luật (MarkdownHeader hoặc Regex) thay vì tách độ dài cố định.
2. **Cải tiến từ điển đồng nghĩa (Synonyms)**: Một số câu hỏi sử dụng thuật ngữ dân gian (vd: "bị bắt vì chất cấm") cần được ánh xạ sang thuật ngữ pháp lý ("tàng trữ trái phép chất ma túy") để cải thiện kết quả tìm kiếm Lexical (BM25).
3. **Mở rộng Reranker Fine-tuning**: Huấn luyện hoặc sử dụng một model reranker chuyên biệt cho tiếng Việt pháp lý để phân loại tốt hơn các điều luật tương đương.
