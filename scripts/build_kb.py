"""离线建库脚本：扫描课程文档 -> 清洗 -> 滑窗分块 -> 保存 chunks.csv、质检报告与索引元信息。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingest import ingest_directory, save_chunks_and_qc
from src.retriever import CourseRetriever


def main():
    parser = argparse.ArgumentParser(description="构建本地课程知识库索引")
    parser.add_argument("--docs-dir", type=str, default=None, help="文档目录（默认 data/docs，若为空可传 data/sample_docs）")
    parser.add_argument("--out-dir", type=str, default=None, help="索引输出目录（默认 data/index）")
    parser.add_argument("--chunk-size", type=int, default=400, help="分块字符上限，默认 400")
    parser.add_argument("--overlap", type=int, default=60, help="相邻块重叠字符数，默认 60")
    parser.add_argument("--embed-backend", type=str, default="auto", choices=["auto", "local_bge", "api", "offline"], help="向量化后端")
    args = parser.parse_args()

    settings = get_settings()
    docs_dir = Path(args.docs_dir) if args.docs_dir else settings.docs_dir
    out_dir = Path(args.out_dir) if args.out_dir else settings.index_dir

    chunks, qc_items = ingest_directory(
        docs_dir=docs_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_valid_char_ratio=settings.min_valid_char_ratio,
    )
    if not chunks:
        print(f"[提示] 在 {docs_dir} 未切分出任何有效文本块。")
        print("       可先将课程 PDF/TXT/MD 放入 data/docs/，或加参数 --docs-dir data/sample_docs 跑演示语料。")
        return

    paths = save_chunks_and_qc(chunks, qc_items, out_dir)
    retriever = CourseRetriever(chunks, settings=settings, embed_backend=args.embed_backend)
    retriever.save_index(out_dir)

    print("=== 建库完成 ===")
    print(f"文档目录   : {docs_dir}")
    print(f"文档总数   : {len(qc_items)} 份")
    print(f"有效切片数 : {len(chunks)} 块 (chunk_size={args.chunk_size}, overlap={args.overlap})")
    print(f"向量后端   : {retriever.embedder.backend} ({retriever.vector_engine})")
    print(f"BM25 实现  : {retriever.bm25.impl_name}")
    print(f"切片表     : {paths['chunks_csv']}")
    print(f"质检报告   : {paths['qc_csv']}")
    print(f"索引元信息 : {out_dir / 'index_meta.json'}")


if __name__ == "__main__":
    main()
