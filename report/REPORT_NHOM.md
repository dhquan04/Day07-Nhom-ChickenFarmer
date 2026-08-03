# Báo Cáo Nhóm — Lab 7: Embedding & Vector Store

**Nhóm:** ChickenFarmers  
**Thành viên:** Đinh Hoàng Quân, Hoàng Thanh Sơn, Đỗ Việt Tùng, Chinh, Nam  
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
- **Kết quả chạy cá nhân đã có:** 43 chunks với `gemini-embedding-001` trên đúng file đã chốt.

```python
chunker = FixedSizeChunker(chunk_size=500, overlap=50)
```

**Thành viên 2 — Sơn**

- **Loại chiến lược:** `SentenceChunker(max_sentences_per_chunk=3)`.
- **Lý do chọn:** Giữ nguyên câu chính sách, tránh cắt giữa câu và ghép tối đa ba câu liên tiếp.
- **Trạng thái:** Cần chạy lại bằng đúng file, 5 query và cùng embedder để số liệu so sánh công bằng.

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
- **Trạng thái:** Log cũ dùng mock và nạp cả thư mục nên không đưa vào bảng điểm chính thức; cần chạy lại theo lệnh chung.

**Thành viên 5 — Nam**

- **Loại chiến lược:** `Custom` (chunker tự viết theo mục/heading chính sách).
- **Lý do chọn:** Một mục chính sách thường là đơn vị ý nghĩa tương đối trọn vẹn; khi mục quá dài, custom chunker cần tách nhỏ nhưng gắn lại heading vào từng phần con.
- **Trạng thái:** Cần log benchmark chuẩn trên file duy nhất để xác nhận số chunk và Top-3.

### So sánh giữa các thành viên

| Thành viên | Strategy | Corpus / embedder chuẩn | Điểm truy xuất (/10) | Trạng thái |
|------------|----------|-------------------------|----------------------|------------|
| Quân | FixedSize 500, overlap 50 | 1 file Shopee / Gemini | Chờ chấm lại theo bộ query Q5 đã sửa | Có log 43 chunks. |
| Sơn | Sentence, 3 câu | 1 file Shopee / Gemini | Chờ chạy chuẩn | Log cũ không dùng để so sánh. |
| Tùng | Recursive 400, overlap 50 | 1 file Shopee / Gemini | Chờ chạy chuẩn | Chưa có log chuẩn. |
| Chinh | Paragraph | 1 file Shopee / Gemini | Chờ chạy chuẩn | Log mock/cả thư mục không hợp lệ. |
| Nam | Custom theo heading | 1 file Shopee / Gemini | Chờ chạy chuẩn | Cần log đầy đủ. |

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

| # | Kiểm tra chunk liên quan | Trạng thái kết quả nhóm |
|---|--------------------------|-------------------------|
| 1 | Có đồng thời “15 ngày” và “24 giờ”. | Quân: có trong Top-3; các strategy khác chờ log chuẩn. |
| 2 | Có điều kiện liên kết phương thức nhận hoàn tiền. | Quân: có trong Top-3; các strategy khác chờ log chuẩn. |
| 3 | Có “15 lần” và mốc tháng dương lịch. | Quân: có trong Top-3; các strategy khác chờ log chuẩn. |
| 4 | Có “02 ngày lịch” và hệ quả “đồng ý”. | Quân: có trong Top-3; các strategy khác chờ log chuẩn. |
| 5 | Có đủ ba tình huống Người Bán chịu phí. | Query/gold vừa được sửa đầy đủ; tất cả thành viên cần chạy lại trước khi chấm. |

### Failure analysis dự kiến cần kiểm tra

Q2 là failure case cần theo dõi: chunk cùng chủ đề có thể xếp Top-1 trong khi câu chứa điều kiện đầy đủ “chưa liên kết phương thức nhận hoàn tiền” nằm ở Top-2 do ranh giới fixed-size. Khi phân tích phải ghi Top-3, preview, chunk nào chứa đáp án, nguyên nhân và đề xuất như tăng overlap hoặc thử recursive/heading chunker; không chỉ ghi “model sai”.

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
