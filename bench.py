"""Benchmark retrieval cho strategy FixedSizeChunker của một thành viên.

Chạy sau khi nhóm đã đặt đúng 5 tài liệu Shopee vào một thư mục corpus sạch:

    python bench.py --data-dir data/shopee_policies

Mọi thành viên dùng cùng --data-dir, cùng 5 câu hỏi và cùng EMBEDDING_PROVIDER;
chỉ thay đổi chunker trong file benchmark của mình.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from ingest import build_knowledge_base
from src import (
    FixedSizeChunker,
    GeminiEmbedder,
    KnowledgeBaseAgent,
    LocalEmbedder,
    OpenAIEmbedder,
    _mock_embed,
)


STRATEGY_NAME = "FixedSizeChunker(chunk_size=500, overlap=50)"
QUESTIONS = [
    {
        "query": (
            "Trên Shopee, người mua có bao nhiêu ngày để gửi yêu cầu trả hàng/hoàn tiền "
            "đối với sản phẩm thông thường? Thời hạn đối với thực phẩm tươi sống và đông lạnh là bao lâu?"
        ),
        "gold_answer": "15 ngày cho sản phẩm thông thường; 24 giờ cho thực phẩm tươi sống và đông lạnh.",
        "metadata_filter": None,
    },
    {
        "query": (
            "Trên Shopee, người mua đã thanh toán COD nhưng chưa liên kết phương thức nhận hoàn tiền "
            "hợp lệ có gửi yêu cầu trả hàng/hoàn tiền được không?"
        ),
        "gold_answer": "Không; tài khoản phải liên kết thành công phương thức nhận hoàn tiền hợp lệ.",
        "metadata_filter": None,
    },
    {
        "query": "Người mua dùng gói ShopeeVIP được Trả hàng COM tối đa bao nhiêu lần mỗi tháng?",
        "gold_answer": "15 lần trong mỗi tháng dương lịch.",
        "metadata_filter": None,
    },
    {
        "query": (
            "Trên Shopee, người bán phải phản hồi yêu cầu trả hàng/hoàn tiền trong bao lâu kể từ khi "
            "nhận thông báo? Nếu quá hạn không phản hồi thì sao?"
        ),
        "gold_answer": "2 ngày lịch; quá hạn được hiểu là đồng ý với quyết định xử lý của Shopee.",
        "metadata_filter": None,
    },
    {
        "query": "Người bán Shopee phải chịu phí vận chuyển chiều hoàn trả sản phẩm trong những trường hợp nào?",
        "gold_answer": "Yêu cầu được Shopee chấp thuận không do lỗi người mua/đơn vị vận chuyển; đơn giao không thành công; hoặc ngoại lệ khác do Shopee quyết định.",
        "metadata_filter": None,
    },
]


def select_embedder():
    """Chọn cùng embedding backend cho mọi thành viên trong nhóm."""
    # The lab is configured through the project-local .env.  Prefer it over a
    # stale OPENAI_API_KEY inherited from a previous PowerShell session.
    load_dotenv(override=True)
    provider = os.getenv("EMBEDDING_PROVIDER", "mock").strip().lower()
    try:
        if provider == "local":
            return LocalEmbedder()
        if provider == "openai":
            return OpenAIEmbedder()
        if provider == "gemini":
            return GeminiEmbedder()
    except Exception as error:
        print(f"Không khởi tạo được {provider} embedder ({error}); dùng mock.")
    return _mock_embed


def evidence_only_llm(prompt: str) -> str:
    """Không gọi API chat; trả evidence để đối chiếu gold answer khi benchmark."""
    context = prompt.split("Context:\n", 1)[-1].split("\n\nQuestion:", 1)[0]
    return f"[Evidence-only demo; đối chiếu với Gold Answer]\n{context}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy benchmark FixedSizeChunker cho corpus Shopee.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/k4_ecommerce/shopee-returns-policy.md"),
        help="File Markdown chính sách Shopee đã chốt.",
    )
    return parser.parse_args()


def main() -> int:
    # PowerShell on Windows can default to a legacy code page that cannot
    # render Vietnamese output.  Benchmark text is UTF-8 throughout.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    if not args.data_dir.exists() or not args.data_dir.is_file():
        print(f"Không tìm thấy file chính sách Shopee: {args.data_dir}")
        print("Hãy truyền đúng đường dẫn file Markdown đã chốt.")
        return 1

    chunker = FixedSizeChunker(chunk_size=500, overlap=50)
    embedder = select_embedder()
    store = build_knowledge_base(args.data_dir, embedding_fn=embedder, chunker=chunker)
    agent = KnowledgeBaseAgent(store=store, llm_fn=evidence_only_llm)

    print(f"Strategy: {STRATEGY_NAME}")
    print(f"Embedder: {getattr(embedder, '_backend_name', embedder.__class__.__name__)}")
    print(f"Corpus: {args.data_dir}")
    print(f"Số chunk đã nạp: {store.get_collection_size()}")

    for number, item in enumerate(QUESTIONS, start=1):
        metadata_filter = item["metadata_filter"]
        if metadata_filter:
            results = store.search_with_filter(item["query"], top_k=3, metadata_filter=metadata_filter)
        else:
            results = store.search(item["query"], top_k=3)

        print(f"\n{'=' * 72}\nCâu {number}: {item['query']}")
        print(f"Gold answer: {item['gold_answer']}")
        print(f"Metadata filter: {metadata_filter or 'Không'}")
        if not results:
            print("Không có kết quả. Kiểm tra metadata/corpus, đặc biệt customer_role=seller.")
            continue
        for rank, result in enumerate(results, start=1):
            preview = result["content"].replace("\n", " ")[:300]
            print(
                f"Top-{rank}: score={result['score']:.4f}; "
                f"doc_id={result['metadata'].get('doc_id')}; preview={preview}"
            )

        # Gọi đúng lớp RAG của bài lab: agent tự truy xuất top-3, tạo prompt
        # từ context, rồi chuyển prompt vào llm_fn để tạo câu trả lời.
        print("Câu trả lời của Agent (evidence-only):")
        print(
            agent.answer(
                item["query"],
                top_k=3,
                metadata_filter=metadata_filter,
            )[:900]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
