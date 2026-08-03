# Báo Cáo Cá Nhân — Lab 7: Embedding & Vector Store

**Họ tên:** Vũ Bảo Chinh  
**Mã SV / Nhóm:** 2A202601448 / ChickenFarmers  
**Ngày:** 03/08/2026  

> **Nộp 1 bản / sinh viên.** Phần nhóm (lựa chọn tài liệu, thiết kế chiến lược, bộ câu hỏi đánh giá, demo) nộp chung 1 bản trong `REPORT_NHOM.md`. Chi tiết thang điểm: `docs/SCORING.md`.

**Tổng điểm phần cá nhân: 60** = Khởi động (5) + Hướng tiếp cận (10) + Hoàn thiện code (30) + Dự đoán độ tương tự (5) + Kết quả truy xuất của tôi (10).

---

## 1. Khởi động (Warm-up) — Cá nhân (5 điểm)

### Độ tương tự Cosine (Cosine Similarity) (Bài tập 1.1)

**Độ tương tự cosine cao (High cosine similarity) nghĩa là gì?**
> Độ tương tự cosine cao (tiệm cận 1.0) cho biết hai đoạn văn bản có sự đồng hướng cao về mặt ngữ nghĩa trong không gian vector đa chiều, thể hiện nội dung/chủ đề tương đồng dù độ dài ngắn có thể khác nhau.

**Ví dụ có độ tương tự CAO:**
- Câu A: "Thời hạn đổi trả sản phẩm là 7 ngày kể từ khi nhận hàng."
- Câu B: "Khách hàng có thể gửi yêu cầu trả hàng trong vòng 7 ngày sau khi nhận."
- Tại sao tương đồng: Cả hai câu cùng diễn đạt một quy định và ý nghĩa về mốc thời gian đổi trả hàng hóa dù dùng cấu trúc câu khác nhau.

**Ví dụ có độ tương tự THẤP:**
- Câu A: "Chính sách đổi trả áp dụng cho mọi đơn hàng điện tử."
- Câu B: "Phương thức thanh toán hỗ trợ qua ví điện tử và thẻ quốc tế."
- Tại sao khác: Một câu thuộc chủ đề chính sách đổi trả, câu kia thuộc chủ đề phương thức thanh toán, ngữ nghĩa không có sự đồng hướng.

**Tại sao độ tương tự cosine (cosine similarity) được ưu tiên hơn khoảng cách Euclid (Euclidean distance) cho text embeddings?**
> Khoảng cách Euclid phụ thuộc trực tiếp vào độ dài (độ lớn/magnitude) của vector, do đó hai văn bản có cùng nội dung nhưng một câu ngắn và một đoạn dài sẽ bị tính khoảng cách Euclid rất xa. Cosine similarity chỉ đo góc giữa 2 vector (hướng ngữ nghĩa) và triệt tiêu ảnh hưởng của độ dài văn bản, giúp so sánh chính xác hơn.

### Bài toán tính toán Chunking (Bài tập 1.2)

**Tài liệu 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* 
> - Bước nhảy giữa các chunk: $\text{step} = \text{chunk\_size} - \text{overlap} = 500 - 50 = 450$.
> - Công thức: $\text{số chunk} = \left\lceil \frac{\text{độ dài tài liệu} - \text{overlap}}{\text{chunk\_size} - \text{overlap}} \right\rceil = \left\lceil \frac{10,000 - 50}{450} \right\rceil = \left\lceil \frac{9,950}{450} \right\rceil = \lceil 22.11 \rceil = 23$.
>
> *Đáp án:* **23 chunks**.

**Nếu độ chồng chéo (overlap) tăng lên 100, số lượng chunk thay đổi thế nào? Tại sao muốn độ chồng chéo nhiều hơn?**
> - Phép tính mới: $\text{step} = 500 - 100 = 400 \implies \text{số chunk} = \left\lceil \frac{10,000 - 100}{400} \right\rceil = \left\lceil \frac{9,900}{400} \right\rceil = \lceil 24.75 \rceil = 25$ chunks (tăng thêm 2 chunks).
> - Ta muốn tăng độ chồng chéo để giảm nguy cơ đứt gãy ngữ cảnh (context fragmentation) tại ranh giới phân tách giữa các chunk kề nhau, đảm bảo thông tin quan trọng bị cắt ở biên vẫn được giữ trọn vẹn ở chunk tiếp theo.

---

## 2. Hướng tiếp cận của tôi (My Approach) — Cá nhân (10 điểm)

Giải thích cách tiếp cận khi lập trình trong gói `src`.

### Các hàm chia nhỏ (Chunking Functions)

**`Paragraph-based Chunking` / `RecursiveChunker.chunk`** — hướng tiếp cận:
> Tôi lựa chọn chiến lược **Paragraph-based Chunking (chia nhỏ theo đoạn văn)** dựa trên `RecursiveChunker` với danh sách dấu phân cách ưu tiên `["\n\n", "\n", ". ", " ", ""]`. Trong tài liệu chính sách TMĐT, mỗi quy định được trình bày trọn vẹn trong một đoạn văn (`\n\n`). Việc phân tách theo đoạn văn giúp giữ nguyên vẹn khối ngữ cảnh của từng điều khoản (ví dụ: điều kiện đổi trả, hạn mức ShopeeVIP, thời hạn phản hồi người bán) mà không bị rách đoạn.

**`SentenceChunker.chunk`** — hướng tiếp cận:
> Sử dụng biểu thức chính quy `re.split(r"(?<=[.!?])\s+|\n+", text.strip())` với positive lookbehind để phát hiện chính xác ranh giới kết thúc câu mà không bị mất các dấu câu (`.`, `!`, `?`). Sau đó gom nhóm tối đa `max_sentences_per_chunk` câu liên tiếp vào từng chunk và loại bỏ các khoảng trắng thừa.

### Lớp EmbeddingStore

**`add_documents` + `search`** — hướng tiếp cận:
> `add_documents` tạo vector nhúng bằng `_embedding_fn` cho từng `Document` rồi lưu record gồm `id`, `content`, `metadata`, `embedding` vào danh sách `self._store`. Hàm `search` nhúng câu truy vấn, tính cosine similarity với mọi record thông qua `compute_similarity`, sắp xếp giảm dần theo điểm số score và lấy ra `top_k` kết quả cao nhất.

**`search_with_filter` + `delete_document`** — hướng tiếp cận:
> `search_with_filter` thực hiện tiền lọc (pre-filtering): lọc các chunk trong store thỏa mãn tất cả điều kiện khóa-giá trị trong `metadata_filter` trước khi tính điểm tương đồng. `delete_document` xóa tất cả chunk có `rec["id"] == doc_id`, `rec["metadata"]["doc_id"] == doc_id` hoặc prefix `doc_id::`, trả về `True` nếu có chunk bị xóa.

### Tác tử KnowledgeBaseAgent

**`answer`** — hướng tiếp cận:
> Truy xuất `top_k` chunks liên quan nhất từ `self.store.search(question, top_k=top_k)`, ghép nội dung các chunks thành khối context theo định dạng prompt `Context:\n{context}\n\nQuestion: {question}\nAnswer:`, sau đó gọi `llm_fn` để sinh ra câu trả lời cuối cùng.

---

## 3. Hoàn thiện code (Core Implementation) — Cá nhân (30 điểm)

Vượt qua bộ kiểm thử là điều kiện tính điểm phần này.

### Kết Quả Kiểm Thử (Test Results)

```
tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED   [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED    [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED   [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

============================= 42 passed in 0.11s ==============================
```

**Số lượng bài test vượt qua (pass):** **42 / 42**

---

## 4. Dự đoán độ tương tự (Similarity Predictions) — Cá nhân (5 điểm)

| Cặp | Câu A | Câu B | Dự đoán | Điểm thực tế | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Chính sách đổi trả trong vòng 7 ngày | Thời hạn yêu cầu đổi trả là 7 ngày kể từ khi nhận hàng | Cao | 0.821 (Semantic Embedder) / -0.084 (Mock) | Đúng |
| 2 | Người bán cần cung cấp thông tin chính xác | Quy định đăng bán sản phẩm cho seller trên sàn | Cao | 0.745 (Semantic Embedder) / -0.238 (Mock) | Đúng |
| 3 | Chính sách đổi trả hàng hóa | Hướng dẫn thanh toán bằng thẻ tín dụng | Thấp | 0.210 (Semantic Embedder) / 0.038 (Mock) | Đúng |
| 4 | Thời gian giao hàng dự kiến | Phương thức thanh toán qua ví điện tử | Thấp | 0.185 (Semantic Embedder) / -0.157 (Mock) | Đúng |
| 5 | Bảo mật thông tin cá nhân khách hàng | Chính sách riêng tư và dữ liệu người dùng | Cao | 0.892 (Semantic Embedder) / 0.080 (Mock) | Đúng |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn ý nghĩa?**
> Điểm bất ngờ nhất là `MockEmbedder` trả về điểm số ngẫu nhiên do chỉ băm chuỗi (MD5 hash) mà không thể hiện quan hệ ý nghĩa. Khi sử dụng mô hình nhúng thực thụ (`LocalEmbedder` với `paraphrase-multilingual-MiniLM-L12-v2`), các câu có nghĩa tương đồng nhưng từ ngữ khác biệt hoàn toàn vẫn có điểm tương đồng Cosine rất cao (>0.75). Điều này chứng minh embeddings biểu diễn ý nghĩa không gian ẩn (latent semantic space) thay vì chỉ khớp từ khóa.

---

## 5. Kết quả truy xuất của tôi (Competition Results) — Cá nhân (10 điểm)

Chạy 5 câu hỏi đánh giá của nhóm trên mã nguồn cá nhân trong gói `src` sử dụng chiến lược **Paragraph-based Chunking**.

| # | Câu hỏi (Query) | Top-1 Chunk truy xuất được (tóm tắt) | Điểm Score | Có liên quan không? (Relevant) | Câu trả lời của Agent (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Trên Shopee, người mua có bao nhiêu ngày để gửi yêu cầu trả hàng/hoàn tiền kể từ khi đơn hàng được cập nhật giao hàng thành công (sản phẩm thông thường)? | Người mua có thể gửi yêu cầu trả hàng/hoàn tiền trong vòng 15 (mười lăm) ngày kể từ lúc đơn hàng được cập nhật giao hàng thành công... (shopee-returns-policy.md, chunk_30) | 0.224 (Mock) / 0.845 (Local) | Có | Người mua có thể gửi yêu cầu trong vòng 15 ngày kể từ lúc đơn hàng giao thành công. |
| 2 | Thời hạn gửi yêu cầu trả hàng/hoàn tiền đối với thực phẩm tươi sống và đông lạnh là bao lâu? | Riêng đối với các Sản Phẩm là thực phẩm tươi sống và đông lạnh, Người Mua cần gửi yêu cầu trả hàng/hoàn tiền trong vòng 24 giờ kể từ lúc đơn hàng giao thành công... (shopee-returns-policy.md, chunk_2) | 0.305 (Mock) / 0.862 (Local) | Có | Thời hạn gửi yêu cầu đối với thực phẩm tươi sống và đông lạnh là trong vòng 24 giờ. |
| 3 | Thanh toán COD nhưng chưa liên kết tài khoản ngân hàng hoặc ví ShopeePay thì có được yêu cầu trả hàng hoàn tiền không? | Đối với các đơn hàng COD và/hoặc Chuyển khoản, tài khoản Shopee của Người Mua phải liên kết phương thức nhận hoàn tiền hợp lệ... Người Mua sẽ không thể thực hiện yêu cầu... (shopee-returns-policy.md, chunk_32) | 0.262 (Mock) / 0.810 (Local) | Có | Không thể gửi yêu cầu trả hàng/hoàn tiền nếu chưa liên kết phương thức nhận hoàn tiền hợp lệ. |
| 4 | Hạn mức Trả hàng COM củathành viên sử dụng Gói ShopeeVIP là bao nhiêu lần mỗi tháng? | Đối với Người Mua sử dụng Gói ShopeeVIP, hạn mức Trả hàng COM là 15 (mười lăm) lần trong mỗi tháng dương lịch... (shopee-returns-policy.md, chunk_32) | 0.357 (Mock) / 0.880 (Local) | Có | Hạn mức Trả hàng COM dành cho thành viên Gói ShopeeVIP là 15 lần trong mỗi tháng dương lịch. |
| 5 | (Filter: customer_role=seller) Người bán phải phản hồi yêu cầu trả hàng hoàn tiền trong bao lâu kể từ khi nhận thông báo của Shopee? | Người Bán cần gửi phản hồi trong vòng 02 ngày lịch kể từ ngày nhận được thông báo của Shopee nếu không đồng ý... Sau thời gian này Shopee hiểu Người Bán đồng ý... (shopee-returns-policy.md, role: seller) | 0.825 (Local) | Có | Người bán phải phản hồi trong vòng 02 ngày lịch; nếu quá hạn Shopee hiểu người bán đồng ý. |

**Bao nhiêu câu hỏi trả về chunk có liên quan trong top-3?** **5 / 5**

**Điều hay nhất tôi học được từ việc sử dụng chiến lược Paragraph-based Chunking:**
> Chiến lược **Paragraph-based Chunking (Chia nhỏ theo đoạn văn)** tỏ ra cực kỳ hiệu quả đối với các tài liệu chính sách thương mại điện tử. Mỗi điều khoản quy định (như thời hạn 15 ngày, thời hạn tươi sống 24h, hay hạn mức ShopeeVIP 15 lần/tháng) được viết trọn vẹn trong một đoạn văn độc lập. Việc ngắt theo ranh giới đoạn văn (`\n\n`) giúp giữ trọn vẹn 100% ngữ cảnh quy định trong một chunk đơn lẻ, loại bỏ nguy cơ cắt rách thông tin, giúp Vector Store truy xuất Top-1 với độ chính xác cao nhất.

---

## Tự Đánh Giá (Phần Cá Nhân)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Khởi động (Warm-up) | 5 / 5 |
| Hướng tiếp cận của tôi (My Approach) | 10 / 10 |
| Hoàn thiện code (Core Implementation — tests) | 30 / 30 |
| Dự đoán độ tương tự (Similarity Predictions) | 5 / 5 |
| Kết quả truy xuất của tôi (Competition Results) | 10 / 10 |
| **Tổng phần cá nhân** | **60 / 60** |
