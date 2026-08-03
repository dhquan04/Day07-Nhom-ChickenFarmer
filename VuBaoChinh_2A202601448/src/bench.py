from __future__ import annotations

import os
from dotenv import load_dotenv

from ingest import build_knowledge_base
from src.agent import KnowledgeBaseAgent
from main import demo_llm, _select_embedder
from src.chunking import RecursiveChunker, SentenceChunker, FixedSizeChunker


class ParagraphChunker:
    """Paragraph-based Chunking strategy for K4 E-commerce Policies."""

    def __init__(self, chunk_size: int = 800) -> None:
        self.chunk_size = chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current_chunk = ""

        for p in paragraphs:
            if len(current_chunk) + len(p) + 2 <= self.chunk_size:
                current_chunk = f"{current_chunk}\n\n{p}" if current_chunk else p
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = p

        if current_chunk:
            chunks.append(current_chunk)

        return chunks



# 5 Benchmark Queries (Đa dạng: Số liệu, Ngoại lệ, Điều kiện, Liệt kê/Chương trình, Metadata Filter/Nghĩa vụ)
BENCHMARK_QUERIES = [
    {
        "id": 1,
        "type": "Số liệu (Number/Deadline)",
        "query": "Trên Shopee, người mua có bao nhiêu ngày để gửi yêu cầu trả hàng/hoàn tiền kể từ khi đơn hàng được cập nhật giao hàng thành công?",
        "filter": None,
        "gold_answer": "Người mua có thể gửi yêu cầu trong vòng 15 ngày kể từ lúc đơn hàng được cập nhật giao hàng thành công.",
        "expected_doc": "shopee-returns-policy.md",
    },
    {
        "id": 2,
        "type": "Ngoại lệ (Exception)",
        "query": "Thời hạn gửi yêu cầu trả hàng/hoàn tiền đối với thực phẩm tươi sống và đông lạnh trên Shopee là bao lâu?",
        "filter": None,
        "gold_answer": "Người mua phải gửi yêu cầu trong vòng 24 giờ kể từ lúc đơn hàng được cập nhật giao hàng thành công.",
        "expected_doc": "shopee-returns-policy.md",
    },
    {
        "id": 3,
        "type": "Điều kiện (Condition)",
        "query": "Thanh toán COD nhưng chưa liên kết tài khoản ngân hàng hoặc ví ShopeePay thì có được yêu cầu trả hàng hoàn tiền không?",
        "filter": None,
        "gold_answer": "Không. Đối với đơn COD/chuyển khoản, tài khoản Shopee phải liên kết phương thức nhận hoàn tiền hợp lệ trước khi thực hiện yêu cầu; nếu chưa liên kết thành công thì không thể gửi yêu cầu.",
        "expected_doc": "shopee-returns-policy.md",
    },
    {
        "id": 4,
        "type": "Chương trình / Liệt kê (Program/Limits)",
        "query": "Hạn mức Trả hàng COM của thành viên sử dụng Gói ShopeeVIP là bao nhiêu lần mỗi tháng?",
        "filter": None,
        "gold_answer": "Hạn mức Trả hàng COM là 15 lần trong mỗi tháng dương lịch, tính từ khi đăng ký gói ShopeeVIP thành công.",
        "expected_doc": "shopee-returns-policy.md",
    },
    {
        "id": 5,
        "type": "Metadata Filter (Nghĩa vụ Người bán - Seller Role)",
        "query": "Người bán phải phản hồi yêu cầu trả hàng hoàn tiền trong bao lâu kể từ khi nhận thông báo của Shopee? Nếu quá hạn không phản hồi thì xử lý thế nào?",
        "filter": {"customer_role": "seller"},
        "gold_answer": "Người bán cần phản hồi trong vòng 02 ngày lịch kể từ ngày nhận thông báo của Shopee. Sau thời hạn này nếu không phản hồi, Shopee hiểu rằng người bán hoàn toàn đồng ý với quyết định xử lý và không có khiếu nại.",
        "expected_doc": "shopee-returns-policy.md",
    },
]


def run_benchmark(data_dir: str = "data/k4_ecommerce"):
    embedder = _select_embedder()
    chunker = ParagraphChunker(chunk_size=800)


    print("==================================================================")
    print(f"BENCHMARK RUNNER — Strategy: {chunker.__class__.__name__}")
    print(f"Corpus directory: {data_dir}")
    backend = getattr(embedder, "_backend_name", embedder.__class__.__name__)
    print(f"Embedding Provider: {backend}")
    print("==================================================================\n")

    store = build_knowledge_base(data_dir, embedding_fn=embedder, chunker=chunker)
    total_chunks = store.get_collection_size()
    print(f"--> Total chunks ingested into EmbeddingStore: {total_chunks}\n")

    agent = KnowledgeBaseAgent(store=store, llm_fn=demo_llm)

    for item in BENCHMARK_QUERIES:
        qid = item["id"]
        qtype = item["type"]
        query = item["query"]
        metadata_filter = item["filter"]

        print(f"------------------------------------------------------------------")
        print(f"QUERY #{qid} [{qtype}]")
        print(f"Question: {query}")
        if metadata_filter:
            print(f"Metadata Filter: {metadata_filter}")

        if metadata_filter:
            results = store.search_with_filter(query, top_k=3, metadata_filter=metadata_filter)
        else:
            results = store.search(query, top_k=3)

        print("\nTop-3 Retrieved Chunks:")
        for idx, r in enumerate(results, 1):
            source = r["metadata"].get("source") or r["metadata"].get("doc_id") or "N/A"
            preview = r["content"][:120].replace("\n", " ")
            print(f"  {idx}. [Score: {r['score']:.4f}] doc_id={r['metadata'].get('doc_id')} (id={r['id']})")
            print(f"     Preview: {preview}...")

        answer = agent.answer(query, top_k=3)
        print(f"\nAgent Generated Answer:\n  {answer}")
        print(f"------------------------------------------------------------------\n")


if __name__ == "__main__":
    run_benchmark()
