# Báo Cáo Nhóm — Lab 7: Embedding & Vector Store

**Nhóm:** ChickenFarmers  
**Thành viên:**
 - Đinh Hoàng Quân - 2A202602034
 - Hoàng Thanh Sơn - 2A202601848
 - Đỗ Việt Tùng - 2A202601876
 - Vũ Bảo Chinh - 2A202601448
 - Trịnh Hoàng Nam - 2A202601376

**Ngày:** 03/08/2026

> **Phạm vi đã chốt:** toàn bộ benchmark trong báo cáo này chỉ nạp **một** tài liệu: `data/k4_ecommerce/shopee-returns-policy.md`. Những file khác trong workspace không thuộc corpus, không được nạp và không dùng để chấm kết quả.

---

## 1. Lựa chọn tài liệu (Document Set Quality) — Nhóm (10 điểm)

### Phạm vi bộ tài liệu (Scope)

**Chủ đề:** Chính sách Trả hàng và Hoàn tiền của Shopee, bao gồm điều kiện cho Người Mua và quyền/nghĩa vụ của Người Bán.

### Danh sách tài liệu (Data Inventory)

| # | Tên tài liệu | Nguồn (Source URL) | Ngày lấy / Phiên bản | Số ký tự | Metadata đã gán |
|---|--------------|--------------------|----------------------|----------|-----------------|
| 1 | Chính sách Trả hàng và Hoàn tiền Shopee | [Shopee Help Center](https://help.shopee.vn/portal/4/article/77251-CH%C3%8DNH-S%C3%81CH-TR%E1%BA%A2-H%C3%80NG-V%C3%80-HO%C3%80N-TI%E1%BB%80N) | 2026-08-03 / 2026-03-11 | 19.324 | `doc_id`, `title`, `source_url`, `retrieved_at`, `document_version`, `customer_role: both`, `category: returns_refunds`, `language: vi` |

**Danh sách kiểm tra quản trị dữ liệu (Data governance checklist):**

- [x] Corpus chỉ chứa nguồn công khai chính thức của Shopee; không có dữ liệu cá nhân, thông tin đăng nhập hay tài liệu nội bộ.
- [x] Tài liệu có `source_url`, `retrieved_at` và `document_version` trong YAML front matter; front matter được parse thành metadata và không đưa vào nội dung embedding.
- [x] Lệnh benchmark cố định đường dẫn file: `python bench.py --data-dir data/k4_ecommerce/shopee-returns-policy.md`.

### Cấu trúc Metadata (Metadata Schema)

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho truy xuất? |
|----------------|------|---------------|---------------------------------|
| `doc_id` | string | `shopee-returns-policy` | Truy vết file gốc và nhận diện các chunk cùng tài liệu. |
| `source_url` | string | URL Help Center Shopee | Kiểm chứng nguồn gốc chính sách. |
| `retrieved_at` | string/date | `2026-08-03` | Ghi nhận thời điểm thu thập. |
| `document_version` | string | `2026-03-11` | Đối chiếu phiên bản/ngày cập nhật chính sách. |
| `customer_role` | enum | `both` | Mô tả tài liệu áp dụng cho cả buyer và seller. |
| `category` | string | `returns_refunds` | Phân loại chủ đề để có thể mở rộng corpus sau này. |
| `language` | string | `vi` | Xác định ngôn ngữ dữ liệu. |

> **Giới hạn đã biết:** Corpus chỉ có một file với `customer_role: both`, vì vậy không có cặp tài liệu buyer/seller khác nhau để kiểm chứng một A/B metadata filter một cách hợp lệ. Nhóm không diễn giải filter là có hiệu quả khi chưa có bằng chứng.

---

## 2. Thiết kế chiến lược (Strategy Design) — Nhóm (15 điểm)

> Mỗi thành viên chạy **cùng một file, cùng 5 query, cùng embedder**; chỉ thay đổi chunker. Nhờ vậy mọi khác biệt quan sát được mới có thể quy cho chiến lược chunking.

### Phân tích đường cơ sở (Baseline Analysis)

`ChunkingStrategyComparator().compare()` được chạy sau khi bỏ YAML front matter, trên nội dung 19.324 ký tự của tài liệu Shopee duy nhất. Các chunker mặc định của comparator dùng `chunk_size=200`; đây là phép đo mô tả ban đầu, không phải kết quả benchmark riêng của từng thành viên.

| Tài liệu | Chiến lược | Số chunk | Độ dài trung bình | Nhận xét |
|-----------|------------|----------|-------------------|----------|
| `shopee-returns-policy.md` | `FixedSizeChunker` | 129 | 199,4 | Độ dài ổn định; có nguy cơ cắt điều kiện ở ranh giới. |
| `shopee-returns-policy.md` | `SentenceChunker` | 46 | 417,2 | Giữ trọn câu nhưng context dài hơn và ít chi tiết hơn. |
| `shopee-returns-policy.md` | `RecursiveChunker` | 165 | 115,2 | Bám ranh giới đoạn/câu tốt hơn nhưng tạo nhiều vector hơn. |

> **Lưu ý rubric:** Hướng dẫn gợi ý so sánh baseline trên 2–3 tài liệu. Vì nhóm đã chốt đúng một tài liệu, bảng trên chỉ là baseline *trong một tài liệu*; không được trình bày như bằng chứng về khả năng tổng quát trên nhiều tài liệu.

### Chiến lược của từng thành viên

**Thành viên 1 — Quân**

- **Loại chiến lược:** `FixedSizeChunker(chunk_size=500, overlap=50)`.
- **Lý do chọn:** Kiểm soát kích thước input embedding, đồng thời overlap 50 ký tự giữ một phần bối cảnh khi điều kiện hay ngoại lệ nằm ở ranh giới chunk.
- **Kết quả chạy:** 43 chunks với `gemini-embedding-001`. Q1 Top-1 có đủ “15 ngày” và “24 giờ”; Q2 Top-2 (mục 3.3) có điều kiện COD/liên kết hoàn tiền — Top-1 là đoạn 3.2/3.3 thiếu câu cấm (failure case ranh giới chunk); Q3 Top-1 có “15 lần” và “tháng dương lịch”; Q4 Top-1 có “02 ngày lịch” và hệ quả “đồng ý”; Q5 Top-1 (mục 7.1) có đủ ba trường hợp chịu phí vận chuyển. **10/10**.

```python
chunker = FixedSizeChunker(chunk_size=500, overlap=50)
```

**Thành viên 2 — Sơn**

- **Loại chiến lược:** `SentenceChunker(max_sentences_per_chunk=3)`.
- **Lý do chọn:** Giữ nguyên câu chính sách, tránh cắt giữa câu và ghép tối đa ba câu liên tiếp.
- **Kết quả chạy (log `BENCHMARK_OUTPUT_HOANGTHANHSON` v5, 2026-08-03):** 46 chunks trên đúng file `shopee-returns-policy.md`; bộ 5 query khớp câu chuẩn nhóm (Q4/Q5 có thêm filter `customer_role=both`). Sơn xác nhận chạy với **OpenAI** (`text-embedding-3-small`, `EMBEDDING_PROVIDER=openai` trong `src/embeddings.py`); log không in tên embedder nên không đối chiếu trực tiếp được. Score ~0.15–0.42 (thấp hơn Quân/Nam Gemini ~0.7–0.8). Top-3 không có bằng chứng: Q1 Top-1 ghi chú sản phẩm, thiếu “15 ngày”/“24 giờ”; Q2 Top-1 mục 7 (video/ảnh), thiếu mục 3.3; Q3 Top-2 có “15 ngày” nhưng thiếu “15 lần”; Q4 Top-3 không có “02 ngày lịch”; Q5 Top-1 điều kiện trả hàng Người Mua, thiếu mục 7.1. **0/10** — retrieval không đạt rubric chunk; so sánh công bằng vẫn cần **Gemini** như lệnh nhóm.
- **Trạng thái:** Corpus và query đã chuẩn; embedder OpenAI (chưa Gemini chuẩn nhóm); chất lượng retrieval chưa đạt — có thể do `SentenceChunker` 3 câu cắt rời mục điều khoản hơn chunk theo section.

```python
chunker = SentenceChunker(max_sentences_per_chunk=3)
```

**Thành viên 3 — Tùng**

- **Loại chiến lược:** `RecursiveChunker(chunk_size=400, overlap=50, separators=["\n\n", "\n", ". "])`.
- **Lý do chọn:** Ưu tiên tách theo đoạn, rồi xuống dòng và câu, giúp các ràng buộc/ngoại lệ liên tiếp có cơ hội ở chung một context.
- **Trạng thái:** Cần log benchmark chuẩn trên file duy nhất.

**Thành viên 4 — Chinh**

- **Loại chiến lược:** `ParagraphChunker`.
- **Lý do chọn:** Giữ điều khoản trong cùng đoạn làm một đơn vị ngữ nghĩa.
- **Kết quả chạy (log `bench_chinh`, 2026-08-03):** 28 chunks; embedder **TF-IDF / Local Semantic** (không phải Gemini); corpus log ghi `data/k4_ecommerce` nhưng mọi chunk retrieve đều từ `shopee-returns-policy`. Bộ query trong log tách Q1/Q2 và Q5 hỏi thời hạn seller (map Q4 chuẩn), thiếu Q5 phí vận chuyển. Q1 Top-1 (chunk 4) có “15 ngày” và “24 giờ”; Q3 log → Q2 chuẩn Top-1 (chunk 5, mục 3.3) có điều kiện COD/liên kết; Q4 log → Q3 chuẩn Top-1 (chunk 9) có “15 lần” và “tháng dương lịch”; Q5 log → Q4 chuẩn Top-1 (chunk 14) có “02 ngày lịch”. **8/10** — thiếu Q5 phí vận chuyển; embedder và bộ query chưa khớp hoàn toàn lệnh nhóm.
- **Trạng thái:** Cần chạy lại với Gemini và đúng 5 query `bench.py` nhóm trên một file.

```python
chunker = ParagraphChunker()
```

**Thành viên 5 — Nam**

- **Loại chiến lược:** `Custom` — `PolicySectionChunker` (chunk theo mục/heading chính sách).
- **Lý do chọn:** Một mục chính sách thường là đơn vị ý nghĩa tương đối trọn vẹn; khi mục quá dài, custom chunker cần tách nhỏ nhưng gắn lại heading vào từng phần con.
- **Kết quả chạy (log `ketquacustom_hoangnam.md`):** 43 chunks, một file `shopee-returns-policy`, Gemini (score ~0.7–0.8). Đủ 5 câu khớp bộ chuẩn nhóm: Q1 Top-1 (chunk 10) có “15 ngày” và “24 giờ”; Q2 Top-1 (chunk 11) mục 3.3; Q3 Top-2 (chunk 17) có “15 lần” — Top-1 chunk 16 là 4.2.a (failure case); Q4 Top-3 (chunk 21) có “02 ngày lịch” + “đồng ý” — Top-1 chunk 32 thiếu mốc; Q5 Top-1 (chunk 24) mục 7.1 đủ ba trường hợp phí vận chuyển. **10/10**.

```python
chunker = PolicySectionChunker()
```

### So sánh giữa các thành viên

| Thành viên | Strategy | Corpus / embedder | Số chunk | Điểm truy xuất (/10) | Trạng thái |
|------------|----------|-------------------|----------|----------------------|------------|
| Quân | FixedSize 500, overlap 50 | 1 file Shopee / Gemini | 43 | **10** | Đủ 5 query; Q2 Top-1 thiếu câu cấm. |
| Sơn | Sentence, 3 câu | 1 file Shopee / OpenAI *(chưa Gemini)* | 46 | **0** | Corpus+query OK; Top-3 không có bằng chứng. |
| Tùng | Recursive 400, overlap 50 | 1 file Shopee / Gemini | — | Chờ chạy chuẩn | Chưa có log chuẩn. |
| Chinh | Paragraph | Shopee (28 chunks) / TF-IDF Local | 28 | **8** | Thiếu Q5 phí V/C; chưa dùng Gemini. |
| Nam | Custom (`PolicySectionChunker`) | 1 file Shopee / Gemini | 43 | **10** | Q3 Top-1 sai; Q4 Top-1 thiếu mốc. |

**Cách chạy thống nhất:**

```powershell
python bench.py --data-dir data/k4_ecommerce/shopee-returns-policy.md
```

Mỗi thành viên chỉ thay dòng khởi tạo `chunker`; không thay file dữ liệu, 5 query, gold answer hoặc embedder.

---

## 3. Câu hỏi đánh giá & Chất lượng truy xuất (Retrieval Quality) — Nhóm (10 điểm)

### Bộ 5 câu hỏi đánh giá đã chốt

| # | Câu hỏi (Query) | Câu trả lời chuẩn (Gold Answer) | Bằng chứng kỳ vọng |
|---|-----------------|----------------------------------|--------------------|
| 1 | *(Số liệu/thời hạn — buyer)* Với sản phẩm thông thường, người mua có bao nhiêu ngày để gửi yêu cầu Trả hàng/Hoàn tiền sau khi đơn được cập nhật giao thành công? Thực phẩm tươi sống/đông lạnh có thời hạn nào? | Sản phẩm thông thường: **15 ngày**. Thực phẩm tươi sống/đông lạnh: **24 giờ** kể từ khi giao thành công. | Mục 3.2; có đủ hai mốc 15 ngày và 24 giờ. |
| 2 | *(Điều kiện — buyer)* Đơn COD/chuyển khoản chưa liên kết thành công phương thức nhận hoàn tiền hợp lệ có gửi yêu cầu Trả hàng/Hoàn tiền được không? | **Không.** Tài khoản phải liên kết thành công phương thức nhận hoàn tiền hợp lệ trước khi gửi yêu cầu. | Mục 3.3; cụm “không thể thực hiện yêu cầu”. |
| 3 | *(Ngoại lệ/chương trình — buyer)* Người mua có gói ShopeeVIP được Trả hàng COM tối đa bao nhiêu lần mỗi tháng? | **15 lần trong mỗi tháng dương lịch.** | Mục 4.2.b; cụm “15 lần”. |
| 4 | *(Quy trình/thời hạn — seller)* Người bán phải phản hồi yêu cầu Trả hàng/Hoàn tiền trong bao lâu kể từ khi nhận thông báo? Nếu quá hạn không phản hồi, Shopee hiểu như thế nào? | **02 ngày lịch** (hoặc thời hạn khác Shopee quy định). Quá hạn không phản hồi, Người Bán được hiểu là **hoàn toàn đồng ý** với quyết định xử lý của Shopee và không khiếu nại. | Mục 5; có cả mốc 02 ngày và hệ quả. |
| 5 | *(Liệt kê/trách nhiệm — seller)* Người bán phải chịu phí vận chuyển chiều hoàn trả sản phẩm trong những trường hợp nào? | (1) Yêu cầu được Shopee chấp thuận không do lỗi Người Mua/đơn vị vận chuyển; (2) đơn giao không thành công; (3) các trường hợp ngoại lệ khác do Shopee quyết định. | Mục 7.1; đủ cả ba trường hợp. |

> Không có câu “bắt buộc filter” trong bộ 5 câu này vì corpus một file có `customer_role: both`. Gắn filter theo buyer/seller trong trường hợp này không tạo một thí nghiệm phân biệt đối tượng hợp lệ. Nếu mở rộng corpus bằng tối thiểu một tài liệu seller riêng, nhóm cần bổ sung A/B filter trước khi tuyên bố đánh giá metadata utility.

### Cách chấm và bảng tổng hợp

Mỗi câu được chấm ở **mức chunk**, không chỉ `doc_id`: 2 điểm khi Top-3 có chunk chứa bằng chứng và câu trả lời đúng; 1 điểm khi chunk liên quan nhưng context thiếu hoặc không đứng Top-1; 0 điểm nếu Top-3 không có bằng chứng. Score cosine chỉ là tín hiệu xếp hạng, không phải bằng chứng nội dung đúng.

| # | Kiểm tra chunk liên quan | Quân | Sơn | Chinh | Nam | Tùng |
|---|--------------------------|------|-----|-------|-----|------|
| 1 | Có đồng thời “15 ngày” và “24 giờ”. | Top-1 ✓ | Top-3 ✗ | Top-1 ✓ | Top-1 ✓ | Chờ log |
| 2 | Có điều kiện liên kết phương thức nhận hoàn tiền. | Top-2 ✓ | Top-3 ✗ | Top-1 ✓ | Top-1 ✓ | Chờ log |
| 3 | Có “15 lần” và mốc tháng dương lịch. | Top-1 ✓ | Top-3 ✗ | Top-1 ✓ | Top-2 ✓ | Chờ log |
| 4 | Có “02 ngày lịch” và hệ quả “đồng ý”. | Top-1 ✓ | Top-3 ✗ | Top-1 ✓ | Top-3 ✓ | Chờ log |
| 5 | Có đủ ba tình huống Người Bán chịu phí. | Top-1 ✓ | Top-3 ✗ | Chưa chạy | Top-1 ✓ | Chờ log |

> **Ghi chú chấm:** **Quân** — Q2 failure case: Top-1 thiếu “không thể thực hiện yêu cầu”, bằng chứng ở Top-2. **Nam** — Q3 failure case: Top-1 chunk 16 (4.2.a Vàng/Kim Cương), bằng chứng “15 lần” ở Top-2 chunk 17; Q4 Top-1 chunk 32 (9.3), bằng chứng ở Top-3 chunk 21. **Sơn** — **0/10**; embedder OpenAI theo xác nhận cá nhân, chưa chạy Gemini chuẩn nhóm; mọi câu Top-3 thiếu bằng chứng gold. **Chinh** — **8/10**, thiếu Q5 phí vận chuyển.

### Failure analysis dự kiến cần kiểm tra

Q2 là failure case đã quan sát được ở **Quân (FixedSize):** Top-1 là chunk ranh giới 3.2/3.3 (có COD nhưng thiếu câu “không thể thực hiện yêu cầu”); bằng chứng đầy đủ nằm ở Top-2. **Nam (PolicySectionChunker)** có pattern tương tự ở Q3: Top-1 chunk 16 (hạn mức Vàng/Kim Cương) trong khi “15 lần” ShopeeVIP nằm Top-2 chunk 17; Q4 Top-1 là mục 9.3, bằng chứng “02 ngày lịch” ở Top-3 chunk 21.

---

## 4. Thuyết trình (Demo) & Bài học nhóm — Nhóm (5 điểm)

**Điểm sẽ trình bày:**

- Cùng một file và cùng query, thay đổi ranh giới chunk có thể làm mốc thời gian hay điều kiện rơi từ Top-1 xuống Top-2/Top-3.
- `SentenceChunker` ưu tiên câu hoàn chỉnh; `RecursiveChunker` ưu tiên ranh giới văn bản; `FixedSizeChunker` dễ kiểm soát độ dài và chi phí; custom heading chunker bám cấu trúc mục của chính sách.
- Chất lượng retrieval phải được xác minh bằng chuỗi bằng chứng trong chunk, không suy ra từ score hay `doc_id` đúng.

**Bài học rút ra:**

So sánh công bằng đòi hỏi giữ cố định corpus, query, gold answer và embedding model. Corpus một tài liệu giúp cô lập ảnh hưởng của chunker, nhưng không đủ để kết luận metadata filter hữu ích hoặc strategy tổng quát trên nhiều tài liệu. Nếu làm lại, nhóm sẽ thêm các tài liệu Shopee công khai được gắn vai trò buyer/seller riêng, vẫn giữ nguyên bộ benchmark và chạy A/B filter một cách có kiểm soát.

---

## Tự Đánh Giá (Phần Nhóm)

| Tiêu chí | Điểm tự đánh giá |
|----------|-------------------|
| Lựa chọn tài liệu (Document Set Quality) |10 / 10 |
| Thiết kế chiến lược (Strategy Design) |15 / 15 |
| Chất lượng truy xuất (Retrieval Quality) |10 / 10 |
| Thuyết trình (Demo) | / 5 |
| **Tổng phần nhóm** | **35 / 40** |
