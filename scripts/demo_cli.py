"""交互式/单句问答演示脚本：展示路由选择、检索片段、相似度得分、引用标注与拒答过程。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingest import ingest_directory, load_chunks
from src.llm_client import LLMClient
from src.retriever import CourseRetriever
from src.skill_router import CourseSkillRouter
from src.tools import CourseTools


def load_or_build_chunks(docs_dir: Path, index_dir: Path, chunk_size: int, overlap: int, min_ratio: float):
    chunks_csv = index_dir / "chunks.csv"
    if chunks_csv.exists():
        return load_chunks(chunks_csv)
    chunks, _ = ingest_directory(docs_dir, chunk_size=chunk_size, overlap=overlap, min_valid_char_ratio=min_ratio)
    return chunks


def print_result(res, show_evidence: bool = True):
    print("\n" + "=" * 68)
    print(f"提问     : {res.question}")
    print(f"配置     : Prompt={res.prompt_version} | 检索模式={res.retrieval_mode} | 后端={res.backend_used}")
    print(f"工具路由 : {res.tool_called}（调用次数={res.tool_calls_count}）")
    print(f"门控得分 : {res.top_score:.4f} | 过线={res.gate_passed} | 拒答={res.refused} | 引用校验={res.citation_ok}")
    print(f"耗时     : 检索 {res.retrieval_ms:.1f} ms | 生成 {res.generation_ms:.1f} ms | 总计 {res.latency_ms:.1f} ms")
    if res.notes:
        print(f"运行备注 : {res.notes}")
    if show_evidence and res.evidence_hits:
        print("-" * 68)
        print("检索证据 Top-K：")
        for h in res.evidence_hits:
            preview = h.text.replace("\n", " ")
            if len(preview) > 90:
                preview = preview[:90] + "…"
            print(f"  [片段{h.rank}] {h.chunk_id} | {h.file_name} | {h.page_or_section} | score={h.score:.4f} (vec={h.vector_score:.4f}, bm25={h.bm25_score:.2f})")
            print(f"          {preview}")
    print("-" * 68)
    print("助手回答：")
    print(res.answer)
    print("=" * 68)


def main():
    parser = argparse.ArgumentParser(description="课程资料问答助手 CLI 演示")
    parser.add_argument("--docs-dir", type=str, default=None, help="文档目录（默认优先用 data/index/chunks.csv，否则 data/sample_docs）")
    parser.add_argument("--query", type=str, default=None, help="单句提问模式；不传则进入交互模式")
    parser.add_argument("--prompt-version", type=str, default="P2+T", choices=["P0", "P1", "P2", "P2+T"])
    parser.add_argument("--mode", type=str, default="hybrid", choices=["vector", "bm25", "hybrid"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "api", "offline"], help="LLM 与向量后端")
    parser.add_argument("--embed-backend", type=str, default=None, choices=["auto", "local_bge", "api", "offline"])
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    settings = get_settings()
    if args.docs_dir:
        docs_dir = Path(args.docs_dir)
        chunks, _ = ingest_directory(docs_dir, chunk_size=args.chunk_size, overlap=args.overlap, min_valid_char_ratio=settings.min_valid_char_ratio)
    elif (settings.index_dir / "chunks.csv").exists():
        docs_dir = settings.index_dir
        chunks = load_chunks(settings.index_dir / "chunks.csv")
    else:
        docs_dir = settings.sample_docs_dir
        chunks = load_or_build_chunks(docs_dir, settings.index_dir, args.chunk_size, args.overlap, settings.min_valid_char_ratio)

    if not chunks:
        print(f"[错误] 未加载到文档切片：{docs_dir}")
        return

    emb_backend = args.embed_backend or ("offline" if args.backend == "offline" else "auto")
    retriever = CourseRetriever(chunks, settings=settings, embed_backend=emb_backend)
    tools = CourseTools(retriever, settings=settings)
    llm = LLMClient(settings=settings, backend=args.backend)
    router = CourseSkillRouter(retriever, tools, llm, settings=settings)

    print(f"[已就绪] 语料来源={docs_dir} | 切片数={len(chunks)} | 向量后端={retriever.embedder.backend} | LLM后端={llm.backend}")
    if args.query:
        res = router.answer(
            args.query,
            prompt_version=args.prompt_version,
            retrieval_mode=args.mode,
            top_k=args.top_k,
            use_tools=(args.prompt_version == "P2+T"),
        )
        print_result(res)
        return

    print("输入课程问题回车即可问答；输入 quit / exit 退出。")
    while True:
        try:
            q = input("\n请输入问题 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        res = router.answer(
            q,
            prompt_version=args.prompt_version,
            retrieval_mode=args.mode,
            top_k=args.top_k,
            use_tools=(args.prompt_version == "P2+T"),
        )
        print_result(res)


if __name__ == "__main__":
    main()
