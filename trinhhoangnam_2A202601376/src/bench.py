"""Custom chunking strategies and group benchmark runner (K4 Lab 7)."""
from __future__ import annotations

import re
import sys
import textwrap

DEFAULT_DATA_DIR = "data/k4_ecommerce"
DEFAULT_DOC_IDS = ("shopee-returns-policy",)

BENCHMARK_QUERIES: list[tuple[str, str, dict | None]] = [
    (
        "1",
        "Với sản phẩm thông thường, người mua có bao nhiêu ngày để gửi yêu cầu Trả hàng/Hoàn tiền "
        "sau khi đơn được cập nhật giao thành công? Thực phẩm tươi sống/đông lạnh có thời hạn nào?",
        None,
    ),
    (
        "2",
        "Đơn COD/chuyển khoản chưa liên kết thành công phương thức nhận hoàn tiền hợp lệ "
        "có gửi yêu cầu Trả hàng/Hoàn tiền được không?",
        None,
    ),
    (
        "3",
        "Người mua có gói ShopeeVIP được Trả hàng COM tối đa bao nhiêu lần mỗi tháng?",
        None,
    ),
    (
        "4",
        "Người bán phải phản hồi yêu cầu Trả hàng/Hoàn tiền trong bao lâu kể từ khi nhận thông báo? "
        "Nếu quá hạn không phản hồi, Shopee hiểu như thế nào?",
        None,
    ),
    (
        "5",
        "Người bán Shopee phải chịu phí vận chuyển chiều hoàn trả sản phẩm trong những trường hợp nào?",
        {"doc_id": "shopee-returns-policy"},
    ),
]


class PolicySectionChunker:
    """Chia theo tiêu đề Markdown hoặc điều/khoản đánh số (1., 3.2., 4.2.b).

    Phù hợp chính sách TMĐT có cấu trúc mục — ví dụ ``shopee-returns-policy.md``.
    Mỗi chunk gồm tiêu đề mục + toàn bộ nội dung con cho đến mục kế tiếp.
    """

    _SECTION_START = re.compile(
        r"^(?:#{1,6}\s+|\d+(?:\.\d+)*[a-z]?\.\s+)",
        re.MULTILINE,
    )

    def __init__(self, max_chunk_size: int = 1200) -> None:
        self.max_chunk_size = max_chunk_size

    def chunk(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        starts = [match.start() for match in self._SECTION_START.finditer(text)]
        if not starts:
            return self._split_oversized(text.strip())

        if starts[0] != 0:
            starts = [0, *starts]

        sections: list[str] = []
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(text)
            section = text[start:end].strip()
            if section:
                sections.append(section)

        chunks: list[str] = []
        for section in sections:
            if len(section) <= self.max_chunk_size:
                chunks.append(section)
            else:
                chunks.extend(self._split_oversized(section))
        return chunks

    def _split_oversized(self, section: str) -> list[str]:
        if len(section) <= self.max_chunk_size:
            return [section]

        parts = re.split(r"\n\s*\n", section)
        chunks: list[str] = []
        current = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue
            candidate = f"{current}\n\n{part}".strip() if current else part
            if len(candidate) <= self.max_chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) <= self.max_chunk_size:
                    current = part
                else:
                    chunks.extend(self._hard_split(part))
                    current = ""
        if current:
            chunks.append(current)
        return chunks

    def _hard_split(self, text: str) -> list[str]:
        return [
            text[i : i + self.max_chunk_size].strip()
            for i in range(0, len(text), self.max_chunk_size)
            if text[i : i + self.max_chunk_size].strip()
        ]


class FAQPairChunker:
    """Chia theo cặp Câu hỏi–Trả lời (FAQ) cho trang hỗ trợ TMĐT."""

    _QUESTION = re.compile(
        r"^(?:\*\*)?(?:Câu hỏi|Hỏi|Q)\s*:?(?:\*\*)?\s*",
        re.IGNORECASE | re.MULTILINE,
    )

    def chunk(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        matches = list(self._QUESTION.finditer(text))
        if not matches:
            return PolicySectionChunker().chunk(text)

        chunks: list[str] = []
        for index, match in enumerate(matches):
            start = match.start()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            block = text[start:end].strip()
            if block:
                chunks.append(block)
        return chunks


def build_benchmark_store(
    data_dir: str = DEFAULT_DATA_DIR,
    doc_ids: tuple[str, ...] = DEFAULT_DOC_IDS,
    chunker=None,
    embedding_fn=None,
):
    """Nạp store chỉ từ các ``doc_id`` chỉ định (mặc định: shopee-returns-policy)."""
    from ingest import chunk_document, load_documents
    from src.embeddings import LocalEmbedder
    from src.store import EmbeddingStore

    chunker = chunker or PolicySectionChunker()
    embedding_fn = embedding_fn or LocalEmbedder()
    allowed = set(doc_ids)

    chunk_docs = []
    loaded_ids: list[str] = []
    for doc in load_documents(data_dir):
        if doc.id not in allowed:
            continue
        loaded_ids.append(doc.id)
        chunk_docs.extend(chunk_document(doc, chunker))

    if not chunk_docs:
        raise ValueError(
            f"Không tìm thấy tài liệu {doc_ids} trong {data_dir}. "
            f"Kiểm tra front matter doc_id và đường dẫn file."
        )

    store = EmbeddingStore(collection_name="lab7_benchmark", embedding_fn=embedding_fn)
    store.add_documents(chunk_docs)
    print(f"Corpus: {loaded_ids} → {len(chunk_docs)} chunks")
    return store


def _configure_stdout_utf8() -> None:
    """Giúp terminal Windows in tiếng Việt đúng."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _print_block(title: str, body: str, indent: str = "   ") -> None:
    print(title, flush=True)
    for line in body.splitlines():
        print(f"{indent}{line}", flush=True)
    print(flush=True)


def _print_hit_summary(rank: int, hit: dict) -> None:
    meta = hit["metadata"]
    doc_id = meta.get("doc_id", "?")
    chunk_index = meta.get("chunk_index", "?")
    print(
        f"  [Log] top-{rank}: score={hit['score']:.3f} | doc={doc_id} | chunk={chunk_index}",
        flush=True,
    )


def _print_question_recap(num: str, hits: list[dict], top_k: int = 3) -> None:
    if not hits:
        print(f"  [Tóm tắt Câu {num}] Không có chunk nào trong top-k.", flush=True)
        return
    parts = [
        f"top-{h['rank']} chunk_{h.get('chunk_index', '?')} ({h['score']:.3f})"
        for h in hits
    ]
    print(f"  [Tóm tắt Câu {num}] {len(hits)}/{top_k} hit: {' | '.join(parts)}", flush=True)


def _search_hits(store, query: str, top_k: int, metadata_filter: dict | None):
    if metadata_filter:
        return store.search_with_filter(query, top_k=top_k, metadata_filter=metadata_filter)
    return store.search(query, top_k=top_k)


def run_benchmark(
    data_dir: str = DEFAULT_DATA_DIR,
    doc_ids: tuple[str, ...] = DEFAULT_DOC_IDS,
    chunker=None,
    top_k: int = 3,
    with_agent: bool = True,
) -> list[dict]:
    """Nạp corpus (mặc định chỉ Shopee), chạy 5 câu benchmark, in đầy đủ top-k + agent."""
    _configure_stdout_utf8()
    from src.agent import KnowledgeBaseAgent

    chunker = chunker or PolicySectionChunker()
    store = build_benchmark_store(data_dir, doc_ids=doc_ids, chunker=chunker)
    print(f"Chunker: {chunker.__class__.__name__}\n")

    agent = KnowledgeBaseAgent(store=store, llm_fn=_demo_llm) if with_agent else None
    all_results: list[dict] = []

    for num, query, metadata_filter in BENCHMARK_QUERIES:
        print("=" * 72, flush=True)
        print(f"CÂU {num}", flush=True)
        _print_block("Câu hỏi:", query, indent="  ")
        if metadata_filter:
            print(f"  Metadata filter: {metadata_filter}\n", flush=True)

        hits = _search_hits(store, query, top_k, metadata_filter)
        row = {"num": num, "query": query, "filter": metadata_filter, "hits": [], "agent_answer": None}

        if not hits:
            print("  [Cảnh báo] Retrieval trả về 0 kết quả.\n", flush=True)
        else:
            for rank, hit in enumerate(hits, start=1):
                _print_hit_summary(rank, hit)

            print(flush=True)
            for rank, hit in enumerate(hits, start=1):
                meta = hit["metadata"]
                doc_id = meta.get("doc_id", "?")
                chunk_index = meta.get("chunk_index", "?")
                content = hit["content"].strip()

                print(
                    f"--- Top-{rank} | score={hit['score']:.3f} | doc={doc_id} | chunk={chunk_index} ---",
                    flush=True,
                )
                _print_block("Nội dung chunk:", content, indent="  ")

                row["hits"].append(
                    {
                        "rank": rank,
                        "score": hit["score"],
                        "doc_id": doc_id,
                        "chunk_index": chunk_index,
                        "content": content,
                    }
                )

        _print_question_recap(num, row["hits"], top_k=top_k)

        if agent is not None:
            if metadata_filter:
                print(
                    "  (Agent.answer dùng search không filter; xem chunk retrieval phía trên.)",
                    flush=True,
                )
            answer = agent.answer(query, top_k=top_k)
            row["agent_answer"] = answer
            _print_block("Câu trả lời Agent (RAG):", answer, indent="  ")

        all_results.append(row)
        print(f"  [Xong Câu {num}]", flush=True)
        print(flush=True)

    print("=" * 72, flush=True)
    print("TÓM TẮT TOÀN BỘ BENCHMARK", flush=True)
    for row in all_results:
        _print_question_recap(row["num"], row["hits"], top_k=top_k)
    print(flush=True)

    return all_results


def _demo_llm(prompt: str) -> str:
    """LLM demo: in toàn bộ ngữ cảnh retrieve để đọc grounding (không cắt 150 ký tự)."""
    context_start = prompt.find("Context:\n")
    question_start = prompt.find("Question:")
    if context_start == -1 or question_start == -1:
        return prompt

    context = prompt[context_start + len("Context:\n") : question_start].strip()
    question = prompt[question_start + len("Question:") : prompt.find("Answer:")].strip()
    return (
        f"Câu hỏi: {question}\n\n"
        f"Ngữ cảnh đã retrieve (top-k):\n{textwrap.indent(context, '  ')}"
    )


if __name__ == "__main__":
    _configure_stdout_utf8()
    run_benchmark()
