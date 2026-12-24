"""拒答相似度阈值校准工具：在开发集对比可回答题与拒答题的 top_score 分布。"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingest import ingest_directory
from src.retriever import CourseRetriever


def main():
    parser = argparse.ArgumentParser(description="校准拒答相似度阈值")
    parser.add_argument("--docs-dir", type=str, default="data/sample_docs")
    parser.add_argument("--questions", type=str, default="data/eval_questions_demo.csv")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["vector", "bm25", "hybrid"])
    parser.add_argument("--embed-backend", type=str, default="auto", choices=["auto", "local_bge", "api", "offline"])
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    settings = get_settings()
    chunks, _ = ingest_directory(Path(args.docs_dir), chunk_size=args.chunk_size, overlap=args.overlap)
    retriever = CourseRetriever(chunks, settings=settings, embed_backend=args.embed_backend)
    df_q = pd.read_csv(args.questions, encoding="utf-8-sig", dtype=str).fillna("")

    pos_scores, neg_scores = [], []
    print(f"后端: {retriever.embedder.backend} | BM25: {retriever.bm25.impl_name} | 模式: {args.mode}")
    print("-" * 60)
    for _, row in df_q.iterrows():
        q = str(row["question"])
        cat = str(row["category"])
        _, raw_score = retriever.search(q, top_k=3, mode=args.mode)
        is_neg = str(row.get("should_refuse", "0")).strip() in ("1", "true", "True", "是") or "拒答" in cat
        if is_neg:
            neg_scores.append(raw_score)
            tag = "超纲/拒答"
        else:
            pos_scores.append(raw_score)
            tag = "可回答"
        print(f"{row['query_id']:<6} | {tag:<6} | score={raw_score:.4f} | {q[:32]}")

    print("-" * 60)
    if pos_scores and neg_scores:
        p_min, p_med = float(np.min(pos_scores)), float(np.median(pos_scores))
        n_max, n_med = float(np.max(neg_scores)), float(np.median(neg_scores))
        print(f"可回答组: min={p_min:.4f}, median={p_med:.4f} (n={len(pos_scores)})")
        print(f"应拒答组: max={n_max:.4f}, median={n_med:.4f} (n={len(neg_scores)})")
        if n_max >= p_min:
            print("[警告] 正负样本分数区间重叠，单一阈值无法同时正确分开全部题目。")
            print("       请检查误拒/误放样例，考虑启用精确术语工具或换用更合适的检索后端。")
        else:
            suggested = round((p_min + n_max) / 2.0, 4)
            print(f"参考中位阈值（需在独立验证集复核）: {suggested:.4f}")
            threshold_name = (
                "SIM_THRESHOLD_BM25_BUILTIN"
                if args.mode == "bm25" and retriever.bm25.impl_name == "builtin_bm25"
                else "SIM_THRESHOLD_BM25"
                if args.mode == "bm25"
                else "SIM_THRESHOLD_TFIDF"
                if retriever.embedder.backend == "offline_tfidf"
                else "SIM_THRESHOLD_VECTOR"
            )
            print(f"建议写回 .env: {threshold_name}={suggested:.4f}")
    else:
        print("正负样本不足，无法给出参考阈值。")


if __name__ == "__main__":
    main()
