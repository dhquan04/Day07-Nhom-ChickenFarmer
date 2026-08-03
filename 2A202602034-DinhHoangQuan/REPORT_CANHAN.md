# Báo Cáo Cá Nhân — Lab 7: Embedding & Vector Store

**Họ tên:** Đinh Hoàng Quân
**Nhóm:** ChickenFarmers
**Ngày:** 03/08/2026

> **Nộp 1 bản / sinh viên.** Phần nhóm (lựa chọn tài liệu, thiết kế chiến lược, bộ câu hỏi đánh giá, demo) nộp chung 1 bản trong `REPORT_NHOM.md`. Chi tiết thang điểm: `docs/SCORING.md`.

**Tổng điểm phần cá nhân: 60** = Khởi động (5) + Hướng tiếp cận (10) + Hoàn thiện code (30) + Dự đoán độ tương tự (5) + Kết quả truy xuất của tôi (10).

---

## 1. Khởi động (Warm-up) — Cá nhân (5 điểm)

### Độ tương tự Cosine (Cosine Similarity) (Bài tập 1.1)

**Độ tương tự cosine cao (High cosine similarity) nghĩa là gì?**
> Độ tương tự cosine cao nghĩa là hai embedding có hướng gần nhau, nên hai đoạn văn thường nói về các ý hoặc chủ đề tương tự. Điểm này đo sự tương đồng về hướng biểu diễn thay vì chỉ so sánh độ dài văn bản.

**Ví dụ có độ tương tự CAO:**
- Câu A: Người mua muốn đổi trả sản phẩm bị lỗi.
- Câu B: Khách hàng cần gửi yêu cầu đổi trả khi hàng bị lỗi.
- Tại sao tương đồng: Cả hai câu đều nói về yêu cầu đổi trả đối với hàng bị lỗi.

**Ví dụ có độ tương tự THẤP:**
- Câu A: Chính sách hoàn tiền áp dụng trong bao lâu?
- Câu B: Tôi thích nghe nhạc vào buổi tối.
- Tại sao khác: Một câu về chính sách TMĐT, câu còn lại về sở thích cá nhân; hai chủ đề không liên quan.

**Tại sao độ tương tự cosine (cosine similarity) được ưu tiên hơn khoảng cách Euclid (Euclidean distance) cho text embeddings?**
> Với text embeddings, hướng vector thường biểu diễn ngữ nghĩa quan trọng hơn độ lớn vector. Cosine similarity ít bị ảnh hưởng bởi độ dài văn bản hoặc chuẩn hóa vector, vì vậy phù hợp hơn để xếp hạng mức liên quan.

### Bài toán tính toán Chunking (Bài tập 1.2)

**Tài liệu 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> *Trình bày phép tính:* ceil((10.000 - 50) / (500 - 50)) = ceil(9.950 / 450) = ceil(22,11).
> *Đáp án:* 23 chunks.

**Nếu độ chồng chéo (overlap) tăng lên 100, số lượng chunk thay đổi thế nào? Tại sao muốn độ chồng chéo nhiều hơn?**
> Số chunk tăng thành ceil((10.000 - 100) / (500 - 100)) = ceil(9.900 / 400) = 25 chunks. Overlap lớn hơn giúp giữ được ngữ cảnh nằm ở ranh giới hai chunk, nhưng làm tăng số vector cần lưu và tìm kiếm.

---

## 2. Hướng tiếp cận của tôi (My Approach) — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi lập trình (implement) các phần chính trong gói `src`.

### Các hàm chia nhỏ (Chunking Functions)

**`SentenceChunker.chunk`** — hướng tiếp cận:
> Hàm dùng regex `(?<=[.!?])(?:\s+|$)` để tách ở khoảng trắng sau dấu kết thúc câu nhưng vẫn giữ dấu câu trong câu trước. Hàm bỏ chuỗi rỗng và khoảng trắng thừa, sau đó gom tối đa `max_sentences_per_chunk` câu thành một chunk. Với đầu vào trống hoặc chỉ có khoảng trắng, hàm trả về danh sách rỗng.

**`RecursiveChunker.chunk` / `_split`** — hướng tiếp cận:
> Thuật toán ưu tiên tách lần lượt theo đoạn trống, xuống dòng, dấu chấm-khoảng trắng, khoảng trắng rồi cuối cùng theo ký tự. Các phần nhỏ được ghép lại khi chưa vượt `chunk_size`; phần quá dài được gọi đệ quy với các separator có mức ưu tiên thấp hơn. Base case là chuỗi rỗng, chuỗi đã không vượt quá kích thước, hoặc không còn separator để dùng thì cắt theo kích thước cố định.

### Lớp EmbeddingStore

**`add_documents` + `search`** — hướng tiếp cận:
> Khi thêm tài liệu, mỗi nội dung được embedding và lưu cùng ID, metadata và vector; nếu ChromaDB có sẵn thì dùng collection riêng của store, nếu không thì dùng danh sách trong bộ nhớ. Khi tìm kiếm, câu hỏi cũng được embedding, sau đó các kết quả được xếp hạng giảm dần theo tích vô hướng với vector đã chuẩn hóa.

**`search_with_filter` + `delete_document`** — hướng tiếp cận:
> `search_with_filter` lọc theo toàn bộ cặp key-value của metadata trước rồi mới tính/xếp hạng độ tương tự trên các ứng viên còn lại. `delete_document` dùng `metadata["doc_id"]` để xóa tất cả chunk của cùng một tài liệu và trả về `True` khi có dữ liệu thực sự bị xóa.

### Tác tử KnowledgeBaseAgent

**`answer`** — hướng tiếp cận:
> Agent truy xuất `top_k` chunk phù hợp, đánh số từng chunk và ghép chúng thành phần `Context` của prompt. Prompt yêu cầu mô hình chỉ sử dụng ngữ cảnh đã cung cấp và nói rõ khi không có đủ bằng chứng, sau đó chuyển prompt cho `llm_fn` để sinh câu trả lời.

---

## 3. Hoàn thiện code (Core Implementation) — Cá nhân (30 điểm)

Vượt qua bộ kiểm thử là điều kiện tính điểm phần này.

### Kết Quả Kiểm Thử (Test Results)

tests/test_solution.py::TestProjectStructure::test_root_main_entrypoint_exists PASSED              [  2%]
tests/test_solution.py::TestProjectStructure::test_src_package_exists PASSED                       [  4%]
tests/test_solution.py::TestClassBasedInterfaces::test_chunker_classes_exist PASSED                [  7%]
tests/test_solution.py::TestClassBasedInterfaces::test_mock_embedder_exists PASSED                 [  9%]
tests/test_solution.py::TestFixedSizeChunker::test_chunks_respect_size PASSED                      [ 11%]
tests/test_solution.py::TestFixedSizeChunker::test_correct_number_of_chunks_no_overlap PASSED      [ 14%]
tests/test_solution.py::TestFixedSizeChunker::test_empty_text_returns_empty_list PASSED            [ 16%]
tests/test_solution.py::TestFixedSizeChunker::test_no_overlap_no_shared_content PASSED             [ 19%]
tests/test_solution.py::TestFixedSizeChunker::test_overlap_creates_shared_content PASSED           [ 21%]
tests/test_solution.py::TestFixedSizeChunker::test_returns_list PASSED                             [ 23%]
tests/test_solution.py::TestFixedSizeChunker::test_single_chunk_if_text_shorter PASSED             [ 26%]
tests/test_solution.py::TestSentenceChunker::test_chunks_are_strings PASSED                        [ 28%]
tests/test_solution.py::TestSentenceChunker::test_respects_max_sentences PASSED                    [ 30%]
tests/test_solution.py::TestSentenceChunker::test_returns_list PASSED                              [ 33%]
tests/test_solution.py::TestSentenceChunker::test_single_sentence_max_gives_many_chunks PASSED     [ 35%]
tests/test_solution.py::TestRecursiveChunker::test_chunks_within_size_when_possible PASSED         [ 38%]
tests/test_solution.py::TestRecursiveChunker::test_empty_separators_falls_back_gracefully PASSED   [ 40%]
tests/test_solution.py::TestRecursiveChunker::test_handles_double_newline_separator PASSED         [ 42%]
tests/test_solution.py::TestRecursiveChunker::test_returns_list PASSED                             [ 45%]
tests/test_solution.py::TestEmbeddingStore::test_add_documents_increases_size PASSED               [ 47%]
tests/test_solution.py::TestEmbeddingStore::test_add_more_increases_further PASSED                 [ 50%]
tests/test_solution.py::TestEmbeddingStore::test_initial_size_is_zero PASSED                       [ 52%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_content_key PASSED            [ 54%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_have_score_key PASSED              [ 57%]
tests/test_solution.py::TestEmbeddingStore::test_search_results_sorted_by_score_descending PASSED  [ 59%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_at_most_top_k PASSED               [ 61%]
tests/test_solution.py::TestEmbeddingStore::test_search_returns_list PASSED                        [ 64%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_non_empty PASSED                       [ 66%]
tests/test_solution.py::TestKnowledgeBaseAgent::test_answer_returns_string PASSED                  [ 69%]
tests/test_solution.py::TestComputeSimilarity::test_identical_vectors_return_1 PASSED              [ 71%]
tests/test_solution.py::TestComputeSimilarity::test_opposite_vectors_return_minus_1 PASSED         [ 73%]
tests/test_solution.py::TestComputeSimilarity::test_orthogonal_vectors_return_0 PASSED             [ 76%]
tests/test_solution.py::TestComputeSimilarity::test_zero_vector_returns_0 PASSED                   [ 78%]
tests/test_solution.py::TestCompareChunkingStrategies::test_counts_are_positive PASSED             [ 80%]
tests/test_solution.py::TestCompareChunkingStrategies::test_each_strategy_has_count_and_avg_length PASSED [ 83%]
tests/test_solution.py::TestCompareChunkingStrategies::test_returns_three_strategies PASSED        [ 85%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_filter_by_department PASSED       [ 88%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_no_filter_returns_all_candidates PASSED [ 90%]
tests/test_solution.py::TestEmbeddingStoreSearchWithFilter::test_returns_at_most_top_k PASSED      [ 92%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_reduces_collection_size PASSED [ 95%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_false_for_nonexistent_doc PASSED [ 97%]
tests/test_solution.py::TestEmbeddingStoreDeleteDocument::test_delete_returns_true_for_existing_doc PASSED [100%]

================================ 42 passed in 1.96s ===========================

**Số lượng bài test vượt qua (pass):** 42 / 42

---

## 4. Dự đoán độ tương tự (Similarity Predictions) — Cá nhân (5 điểm)

| Cặp | Câu A | Câu B | Dự đoán | Điểm thực tế | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | Tôi muốn đổi trả sản phẩm bị lỗi. | Khách hàng cần gửi yêu cầu đổi trả khi hàng bị lỗi. | cao | 0,0485 | Không |
| 2 | Người bán phải mô tả sản phẩm chính xác. | Người bán cần cung cấp giá, mô tả và tình trạng hàng đúng. | cao | 0,1360 | Có |
| 3 | Chính sách hoàn tiền áp dụng trong bao lâu? | Tôi thích nghe nhạc vào buổi tối. | thấp | 0,0781 | Có |
| 4 | Sản phẩm bị cấm không được đăng bán. | Hàng bị hạn chế hoặc bị cấm không được phép niêm yết. | cao | -0,0094 | Không |
| 5 | Người mua cần bằng chứng khi hàng không đúng mô tả. | Hôm nay trời mưa rất to ở Hà Nội. | thấp | 0,1566 | Không |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn ý nghĩa?**
> Cặp 4 có cùng ý nghĩa rất rõ nhưng điểm gần 0, trong khi cặp 5 không liên quan lại có điểm cao hơn. Các kết quả này được đo bằng `MockEmbedder` của bài lab, vốn tạo vector xác định theo chuỗi chứ không biểu diễn ngữ nghĩa thật; vì vậy chúng cho thấy không nên dùng mock để kết luận về chất lượng retrieval. Khi đánh giá chính thức phần nhóm, cần dùng embedder đa ngữ thật, ví dụ local, OpenAI hoặc Gemini.

---

## 5. Kết quả truy xuất của tôi (Competition Results) — Cá nhân (10 điểm)

Chạy **5 câu hỏi đánh giá của nhóm** trên mã nguồn cá nhân của bạn trong gói `src`. **5 câu hỏi này phải trùng với các thành viên cùng nhóm** (xem `REPORT_NHOM.md`).

**Cấu hình chạy:** corpus gồm 1 tài liệu `shopee-returns-policy.md`; `FixedSizeChunker(chunk_size=500, overlap=50)`; 43 chunks; embedder `gemini-embedding-001`; `top_k=3`; không dùng metadata filter. Mỗi query gọi `KnowledgeBaseAgent.answer()`; `llm_fn` đang ở chế độ evidence-only nên agent trả lại các chunk đã truy xuất để đối chiếu với gold answer, không tự sinh câu trả lời mới. Điểm dưới đây là score do Chroma trả về (âm của distance), dùng để xếp hạng tương đối trong cùng một query.

| # | Câu hỏi (Query) | Top-1 Chunk truy xuất được (tóm tắt) | Điểm Score | Có liên quan không? (Relevant) | Bằng chứng Agent trả về (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | Thời hạn gửi yêu cầu trả hàng/hoàn tiền cho sản phẩm thông thường và thực phẩm tươi sống/đông lạnh là bao lâu? | Mục 3.2 nêu 15 ngày cho đơn thông thường và mốc 24 giờ cho thực phẩm tươi sống/đông lạnh. | -0,2466 | Có | Agent trả về hai chunk mục 3.2, chứa trực tiếp cả mốc 15 ngày và 24 giờ. |
| 2 | Đơn COD chưa liên kết phương thức nhận hoàn tiền hợp lệ có gửi yêu cầu trả hàng/hoàn tiền được không? | Top-1 dẫn vào mục 3.3; Top-2 nêu trực tiếp điều kiện phải liên kết phương thức nhận hoàn tiền hợp lệ. | -0,3318 | Có (đáp án trực tiếp ở Top-2) | Agent trả về các chunk mục 3.3; bằng chứng nêu người mua không thể thực hiện yêu cầu nếu chưa liên kết thành công. |
| 3 | Người mua dùng ShopeeVIP được Trả hàng COM tối đa bao nhiêu lần mỗi tháng? | Các chunk ở mục 4.2.b nêu hạn mức ShopeeVIP; Top-2 chứa phần điều kiện tiếp nối. | -0,2320 | Có | Agent trả về chunk mục 4.2.b, có câu nêu hạn mức 15 lần mỗi tháng dương lịch. |
| 4 | Người bán phải phản hồi trong bao lâu và điều gì xảy ra nếu quá hạn? | Mục 5 nêu Người Bán cần phản hồi trong 02 ngày lịch; Top-3 nêu việc Shopee hiểu là người bán đồng ý nếu không phản hồi. | -0,3519 | Có | Agent trả về các chunk mục 5, chứa cả mốc 02 ngày lịch và hệ quả người bán được hiểu là đồng ý. |
| 5 | Khi nào người bán phải chịu phí vận chuyển chiều hoàn trả sản phẩm? | Mục 7.1 nêu trường hợp người bán chịu phí; Top-1 và Top-2 trả về các đoạn ngay trước/sau điều khoản này. | -0,2686 | Có | Agent trả về các chunk mục 7.1–7.2; có bằng chứng về điều kiện người bán chịu phí và các ngoại lệ. |

**Bao nhiêu câu hỏi trả về chunk có liên quan trong top-3?** 5 / 5

**Điều hay nhất tôi học được từ thành viên khác / nhóm khác (qua demo):**
> *Chờ bạn bổ sung sau khi xem demo của thành viên/nhóm khác: strategy nào bạn thấy hay và bạn học được điều gì từ strategy đó?*

---

## Tự Đánh Giá (Phần Cá Nhân)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Khởi động (Warm-up) |5 / 5 |
| Hướng tiếp cận của tôi (My Approach) |10 / 10 |
| Hoàn thiện code (Core Implementation — tests) |30 / 30 |
| Dự đoán độ tương tự (Similarity Predictions) |5 / 5 |
| Kết quả truy xuất của tôi (Competition Results) |10 / 10 |
| **Tổng phần cá nhân** | **60 / 60** |
