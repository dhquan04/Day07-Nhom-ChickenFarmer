# Báo Cáo Cá Nhân — Lab 7: Embedding & Vector Store

**Họ tên:** Trịnh Hoàng Nam
**Nhóm:** ChickenFarmer
**Ngày:** 03/08/2026

> **Nộp 1 bản / sinh viên.** Phần nhóm (lựa chọn tài liệu, thiết kế chiến lược, bộ câu hỏi đánh giá, demo) nộp chung 1 bản trong `REPORT_NHOM.md`. Chi tiết thang điểm: `docs/SCORING.md`.

**Tổng điểm phần cá nhân: 60** = Khởi động (5) + Hướng tiếp cận (10) + Hoàn thiện code (30) + Dự đoán độ tương tự (5) + Kết quả truy xuất của tôi (10).

---

## 1. Khởi động (Warm-up) — Cá nhân (5 điểm)

### Độ tương tự Cosine (Cosine Similarity) (Bài tập 1.1)

**Độ tương tự cosine cao (High cosine similarity) nghĩa là gì?**
> Hai vector embedding hướng gần cùng một phía trong không gian, văn bản mang ý nghĩa tương đồng sẽ có góc giữa hai vector nhỏ, cosine tiến về 1.

**Ví dụ có độ tương tự CAO:**
- Câu A: "Chính sách đổi trả trong vòng 7 ngày."
- Câu B: "Khách hàng được hoàn tiền nếu trả hàng trong 7 ngày."
- Tại sao tương đồng: Cùng nói về thời hạn và điều kiện đổi trả.

**Ví dụ có độ tương tự THẤP:**
- Câu A: "Thời tiết hôm nay đẹp."
- Câu B: "Phí giao hàng được tính theo khu vực."
- Tại sao khác: Khác chủ đề, không chia sẻ ngữ cảnh hay từ khóa liên quan.

**Tại sao độ tương tự cosine (cosine similarity) được ưu tiên hơn khoảng cách Euclid (Euclidean distance) cho text embeddings?**
> Embedding thường được chuẩn hóa (normalize); cosine đo góc giữa hai vector nên phản ánh mức độ liên quan ngữ nghĩa mà ít bị ảnh hưởng bởi độ dài vector. Euclidean nhạy hơn với độ lớn tuyệt đối của từng chiều.

### Bài toán tính toán Chunking (Bài tập 1.2)

**Tài liệu 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> Phép tính: `ceil((10,000 − 50) / (500 − 50)) = ceil(9,950 / 450) = ceil(22.11…) = 23`
> *Đáp án:* **23 chunks**

**Nếu độ chồng chéo (overlap) tăng lên 100, số lượng chunk thay đổi thế nào? Tại sao muốn độ chồng chéo nhiều hơn?**
> Số chunk tăng lên **25** (`ceil(9,900 / 400)`). Overlap lớn hơn giúp thông tin ở ranh giới hai chunk không bị cắt mất — câu hỏi trúng vùng giữa hai đoạn vẫn có cơ hội retrieve được ngữ cảnh đầy đủ.

---

## 2. Hướng tiếp cận của tôi (My Approach) — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi lập trình (implement) các phần chính trong gói `src`.

### Các hàm chia nhỏ (Chunking Functions)

**`SentenceChunker.chunk`** — hướng tiếp cận:
> Dùng regex `(?<=[.!?])\s+|(?<=\.)\n` để tách sau dấu câu, giữ delimiter ở câu trước. Gom tối đa `max_sentences_per_chunk` câu bằng `" ".join()`. Xử lý text rỗng trả `[]`, bỏ qua segment trống sau strip.

**`RecursiveChunker.chunk` / `_split`** — hướng tiếp cận:
> Thử lần lượt separator `\n\n` → `\n` → `. ` → ` ` → cắt theo ký tự. Base case: đoạn ≤ `chunk_size` thì trả về nguyên khối. Đoạn quá dài sau khi split thì đệ quy với separator còn lại; gom các segment nhỏ vào cùng chunk nếu tổng độ dài không vượt ngưỡng.

### Lớp EmbeddingStore

**`add_documents` + `search`** - hướng tiếp cận:
> Mỗi `Document` được embed qua `embedding_fn`, lưu record gồm `id`, `content`, `embedding`, `metadata`. In-memory dùng list dict; có ChromaDB thì gọi `collection.add`. Search embed query rồi xếp hạng bằng dot product (embedding đã normalize nên tương đương cosine).

**`search_with_filter` + `delete_document`** - hướng tiếp cận:
> Lọc metadata **trước** khi search - chỉ giữ record khớp toàn bộ key trong `metadata_filter`. `delete_document` loại mọi chunk có `id` hoặc `metadata["doc_id"]` trùng, trả `True` nếu có bản ghi bị xóa.

### Tác tử KnowledgeBaseAgent

**`answer`** - hướng tiếp cận:
> Gọi `store.search(question, top_k)`, ghép nội dung các chunk bằng `\n\n` làm context. Prompt gồm hướng dẫn + context + câu hỏi + nhãn `Answer:`, rồi truyền vào `llm_fn`.

### Chiến lược custom — `PolicySectionChunker` (`src/bench.py`)

**Hướng tiếp cận:**
> Regex `^(?:#{1,6}\s+|\d+(?:\.\d+)*[a-z]?\.\s+)` tách theo tiêu đề Markdown hoặc mục đánh số (`1.`, `3.2.`, `4.2.b`). Mỗi chunk = một mục + nội dung con; mục > `max_chunk_size` (1200) thì tách thêm theo đoạn trống. Benchmark qua `run_benchmark()` — chỉ nạp `shopee-returns-policy`, embedder `gemini-embedding-001` (theo lệnh nhóm).

---

## 3. Hoàn thiện code (Core Implementation) — Cá nhân (30 điểm)

Vượt qua bộ kiểm thử là điều kiện tính điểm phần này.

### Kết Quả Kiểm Thử (Test Results)

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.1.1, pluggy-1.6.0 -- C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe
cachedir: .pytest_cache
rootdir: D:\AIThucChien\thuchanh\Day07-Nhom\Day07-Nhom-ChickenFarmer
collected 42 items                                                             

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED [4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED [11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_contentPASSED [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED   [ 23%] 
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorterPASSED [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED[ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED    [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED   [ 45%] 
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key
 PASSED [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_keyPPASSED [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0PASSED [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positivePASSED [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

============================= 42 passed in 0.15s ============================== 
```

**Số lượng bài test vượt qua (pass):** 42 / 42

---

## 4. Dự đoán độ tương tự (Similarity Predictions) — Cá nhân (5 điểm)

*(Chạy bằng `LocalEmbedder` + `compute_similarity()` — model `paraphrase-multilingual-MiniLM-L12-v2`, embedding đã normalize.)*

| Cặp | Câu A | Câu B | Dự đoán | Điểm thực tế | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Python là ngôn ngữ lập trình bậc cao | Python is a high-level programming language | cao | 0.69 | Có |
| 2 | Chính sách đổi trả trong 7 ngày | Thời hạn đổi trả và hoàn tiền | cao | 0.61 | Có |
| 3 | Thời tiết hôm nay đẹp | Chính sách giao hàng miễn phí | thấp | 0.67 | Không |
| 4 | Machine learning học từ dữ liệu | Học máy sử dụng thuật toán để học từ dữ liệu | cao | 0.51 | Có |
| 5 | Thanh toán bằng thẻ tín dụng | Quy định thanh toán qua thẻ | cao | 0.64 | Có |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn ý nghĩa?**
> Cặp 3 bất ngờ nhất: hai câu khác chủ đề hoàn toàn nhưng vẫn đạt 0.67 thậm chí cao hơn cặp 4 (cùng nghĩa, khác ngôn ngữ). Có thể do cả hai đều là câu tiếng Việt ngắn, cấu trúc đơn giản nên model bắt được pattern cú pháp chung hơn là nội dung. Embedding không chỉ mã hóa “nghĩa từ” mà còn phản ánh ngôn ngữ, độ dài và ngữ cảnh nên không nên chỉ tin vào một ngưỡng điểm tuyệt đối khi đánh giá retrieval.

---

## 5. Kết quả truy xuất của tôi (Competition Results) — Cá nhân (10 điểm)

**Chiến lược:** `PolicySectionChunker` | **Corpus:** chỉ `shopee-returns-policy` (43 chunks) | **Embedder:** `gemini-embedding-001` | **Log:** `ketquacustom_hoangnam.md` | **Chạy:** `python -m src.bench`

| # | Câu hỏi (Query) | Top-1 Chunk truy xuất được (tóm tắt) | Điểm Score | Có liên quan không? (Relevant) | Câu trả lời của Agent (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Với sản phẩm thông thường, người mua có bao nhiêu ngày gửi yêu cầu Trả hàng/Hoàn tiền? Thực phẩm tươi sống/đông lạnh có thời hạn nào? | `chunk_10` — mục **3.2**: đủ **15 ngày** và **24 giờ** | 0,794 | **Có** — khớp gold answer | Agent có context đủ hai mốc thời hạn |
| 2 | Đơn COD/chuyển khoản chưa liên kết thành công phương thức nhận hoàn tiền hợp lệ có gửi yêu cầu Trả hàng/Hoàn tiền được không? | `chunk_11` — mục **3.3**: "không thể thực hiện yêu cầu" nếu chưa liên kết | 0,675 | **Có** — khớp "Không" | Agent trả lời không được gửi nếu chưa liên kết |
| 3 | Người mua có gói ShopeeVIP được Trả hàng COM tối đa bao nhiêu lần mỗi tháng? | `chunk_16` — mục **4.2.a** (Vàng/Kim Cương); gold answer ở `chunk_17` rank 2: **15 lần**/tháng dương lịch | 0,705 | **Có** — bằng chứng ở Top-2 | Top-1 lệch sang hạn mức khách hàng thân thiết; Top-2 có "15 lần" |
| 4 | Người bán phải phản hồi yêu cầu Trả hàng/Hoàn tiền trong bao lâu? Nếu quá hạn không phản hồi, Shopee hiểu như thế nào? | `chunk_32` — mục **9.3** (hoàn tiền tự động); gold answer ở `chunk_21` rank 3: **02 ngày lịch** + "đồng ý" | 0,803 | **Có** — bằng chứng ở Top-3 | Top-1 thiếu mốc "02 ngày"; Top-3 mục 5 đủ cả thời hạn và hệ quả |
| 5 | Người bán Shopee phải chịu phí vận chuyển chiều hoàn trả sản phẩm trong những trường hợp nào? | `chunk_24` — mục **7.1**: đủ ba trường hợp (chấp thuận không do lỗi buyer/VC, giao không thành công, ngoại lệ) | 0,847 | **Có** — khớp gold answer | Agent có đủ ba tình huống chịu phí vận chuyển |

**Bao nhiêu câu hỏi trả về chunk có liên quan trong top-3?** **5 / 5**

*(Theo rubric nhóm: 10/10 — mọi câu đều có bằng chứng trong Top-3; Q3 và Q4 có failure case Top-1 không phải chunk gold.)*

**Điều hay nhất tôi học được từ thành viên khác / nhóm khác (qua demo):**
> Chunk theo mục điều khoản giúp Q1, Q2, Q5 đạt Top-1 đúng chunk gold, nhưng Q3 và Q4 vẫn lệch: Top-1 nhắc "Trả hàng COM"/"người bán" chung chung thay vì điều khoản cụ thể (4.2.b ShopeeVIP, mục 5). Học từ nhóm: cần kiểm tra Top-3 theo bằng chứng nội dung, không chỉ score; có thể bổ sung metadata `section` hoặc tách nhỏ mục 4.2 khi nhiều hạng mức nằm cùng heading.

---

## Tự Đánh Giá (Phần Cá Nhân)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Khởi động (Warm-up) | 5 / 5 |
| Hướng tiếp cận của tôi (My Approach) | 9 / 10 |
| Hoàn thiện code (Core Implementation — tests) | 30 / 30 |
| Dự đoán độ tương tự (Similarity Predictions) | 5 / 5 |
| Kết quả truy xuất của tôi (Competition Results) | 10 / 10 |
| **Tổng phần cá nhân** | **59 / 60** |
