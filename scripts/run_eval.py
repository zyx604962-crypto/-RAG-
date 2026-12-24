"""单变量对照实验运行脚本：支持实验一（G1~G6）与实验二（E-P0~E-P2+T），并导出日志与盲审表。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingest import ingest_directory
from src.llm_client import LLMClient
from src.retriever import CourseRetriever
from src.skill_router import CourseSkillRouter
from src.tools import CourseTools


def parse_gold_list(raw: str) -> Set[str]:
    if not raw or str(raw).strip() in ("", "nan", "None", "无"):
        return set()
    return {item.strip() for item in str(raw).replace("；", ";").replace(",", ";").split(";") if item.strip()}


def compute_doc_or_chunk_recall_precision(
    hits,
    gold_doc_names: Set[str],
    gold_chunk_ids: Set[str],
) -> Tuple[str, str]:
    if gold_chunk_ids:
        ret_ids = [h.chunk_id for h in hits]
        hit_cnt = len(set(ret_ids) & gold_chunk_ids)
        rec = hit_cnt / len(gold_chunk_ids)
        prec = hit_cnt / len(ret_ids) if ret_ids else 0.0
        return f"{rec:.4f}", f"{prec:.4f}"

    if gold_doc_names:
        matched_gold = set()
        matched_hits = 0
        for h in hits:
            hit_flag = False
            for g in gold_doc_names:
                if g in h.file_name or g in h.page_or_section or g in h.chunk_id:
                    matched_gold.add(g)
                    hit_flag = True
            if hit_flag:
                matched_hits += 1
        rec = len(matched_gold) / len(gold_doc_names)
        prec = matched_hits / len(hits) if hits else 0.0
        return f"{rec:.4f}", f"{prec:.4f}"

    return "", ""


def build_exp1_configs(best_chunk: int = 400, best_overlap: int = 60) -> List[Dict]:
    return [
        {"group": "G1", "chunk_size": 250, "overlap": 40, "mode": "vector", "top_k": 3, "prompt": "P2", "use_tools": False},
        {"group": "G2", "chunk_size": 400, "overlap": 60, "mode": "vector", "top_k": 3, "prompt": "P2", "use_tools": False},
        {"group": "G3", "chunk_size": 600, "overlap": 80, "mode": "vector", "top_k": 3, "prompt": "P2", "use_tools": False},
        {"group": "G4", "chunk_size": best_chunk, "overlap": best_overlap, "mode": "bm25", "top_k": 3, "prompt": "P2", "use_tools": False},
        {"group": "G5", "chunk_size": best_chunk, "overlap": best_overlap, "mode": "hybrid", "top_k": 3, "prompt": "P2", "use_tools": False},
        {"group": "G6", "chunk_size": best_chunk, "overlap": best_overlap, "mode": "hybrid", "top_k": 5, "prompt": "P2", "use_tools": False},
    ]


def build_exp2_configs(chunk_size: int = 400, overlap: int = 60, mode: str = "hybrid", top_k: int = 3) -> List[Dict]:
    return [
        {"group": "E-P0", "chunk_size": chunk_size, "overlap": overlap, "mode": mode, "top_k": top_k, "prompt": "P0", "use_tools": False},
        {"group": "E-P1", "chunk_size": chunk_size, "overlap": overlap, "mode": mode, "top_k": top_k, "prompt": "P1", "use_tools": False},
        {"group": "E-P2", "chunk_size": chunk_size, "overlap": overlap, "mode": mode, "top_k": top_k, "prompt": "P2", "use_tools": False},
        {"group": "E-P2+T", "chunk_size": chunk_size, "overlap": overlap, "mode": mode, "top_k": top_k, "prompt": "P2+T", "use_tools": True},
    ]


def main():
    parser = argparse.ArgumentParser(description="批量运行对照实验并导出日志")
    parser.add_argument("--docs-dir", type=str, default="data/sample_docs", help="课程文档目录")
    parser.add_argument("--questions", type=str, default="data/eval_questions_demo.csv", help="评测题 CSV")
    parser.add_argument("--out-dir", type=str, default="outputs", help="日志输出目录")
    parser.add_argument("--suite", type=str, default="all", choices=["exp1", "exp2", "all"], help="运行实验一、实验二或全部")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "api", "offline"], help="LLM 后端")
    parser.add_argument("--embed-backend", type=str, default=None, choices=["auto", "local_bge", "api", "offline"], help="向量后端")
    parser.add_argument("--best-chunk", type=int, default=400, help="G4~G6 与实验二使用的分块长度")
    parser.add_argument("--best-overlap", type=int, default=60, help="G4~G6 与实验二使用的重叠长度")
    parser.add_argument("--exp2-mode", type=str, default="hybrid", choices=["vector", "bm25", "hybrid"])
    parser.add_argument("--exp2-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=None, help="可选：显式指定统一拒答阈值")
    args = parser.parse_args()

    settings = get_settings()
    docs_dir = Path(args.docs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_backend = args.embed_backend or ("offline" if args.backend == "offline" else "auto")

    df_q = pd.read_csv(args.questions, encoding="utf-8-sig", dtype=str).fillna("")
    if df_q.empty:
        print("[错误] 评测题表为空。")
        return

    configs: List[Dict] = []
    if args.suite in ("exp1", "all"):
        configs.extend(build_exp1_configs(args.best_chunk, args.best_overlap))
    if args.suite in ("exp2", "all"):
        configs.extend(build_exp2_configs(args.best_chunk, args.best_overlap, args.exp2_mode, args.exp2_k))

    retriever_cache: Dict[Tuple[int, int], CourseRetriever] = {}
    llm = LLMClient(settings=settings, backend=args.backend)

    rows: List[Dict] = []
    print(f"启动实验套件={args.suite} | 题量={len(df_q)} | 组数={len(configs)} | LLM后端={llm.backend} | 向量后端={emb_backend}")
    if llm.backend == "offline_mock":
        print("[说明] 当前运行在 offline_mock 烟雾测试模式，仅验证程序链路与导出格式；请配置 .env 获取真实论文实验数据。")

    for cfg in configs:
        key = (cfg["chunk_size"], cfg["overlap"])
        if key not in retriever_cache:
            chunks, _ = ingest_directory(
                docs_dir,
                chunk_size=cfg["chunk_size"],
                overlap=cfg["overlap"],
                min_valid_char_ratio=settings.min_valid_char_ratio,
            )
            retriever_cache[key] = CourseRetriever(chunks, settings=settings, embed_backend=emb_backend)
        retriever = retriever_cache[key]
        tools = CourseTools(retriever, settings=settings)
        router = CourseSkillRouter(retriever, tools, llm, settings=settings)

        print(f"  -> 运行 {cfg['group']}: chunk={cfg['chunk_size']}/{cfg['overlap']}, mode={cfg['mode']}, K={cfg['top_k']}, prompt={cfg['prompt']}")
        for _, qrow in df_q.iterrows():
            qid = str(qrow["query_id"])
            category = str(qrow.get("category", ""))
            question = str(qrow["question"])
            gold_doc_names = parse_gold_list(str(qrow.get("gold_doc_or_section", "")))
            gold_chunk_ids = parse_gold_list(str(qrow.get("gold_ids", "")))
            expected_tool = str(qrow.get("expected_tool", "")).strip()
            should_refuse = str(qrow.get("should_refuse", "0")).strip() in ("1", "true", "True", "是")

            res = router.answer(
                question=question,
                prompt_version=cfg["prompt"],
                retrieval_mode=cfg["mode"],
                top_k=cfg["top_k"],
                use_tools=cfg["use_tools"],
                score_threshold=args.threshold,
            )

            recall_str, prec_str = ("", "")
            if cfg["prompt"] != "P0":
                recall_str, prec_str = compute_doc_or_chunk_recall_precision(
                    res.evidence_hits, gold_doc_names, gold_chunk_ids
                )

            tool_route_ok = ""
            if cfg["use_tools"] and expected_tool:
                tool_route_ok = "1" if expected_tool in res.tool_called else "0"

            rows.append(
                {
                    "query_id": qid,
                    "category": category,
                    "experiment_group": cfg["group"],
                    "chunk_size": cfg["chunk_size"],
                    "overlap": cfg["overlap"],
                    "retrieval_mode": res.retrieval_mode,
                    "top_k": cfg["top_k"],
                    "prompt_version": cfg["prompt"],
                    "should_refuse": "1" if should_refuse else "0",
                    "retrieved_ids": ";".join(h.chunk_id for h in res.evidence_hits),
                    "retrieved_sources": ";".join(f"{h.file_name}({h.page_or_section})" for h in res.evidence_hits),
                    "gold_ids": ";".join(sorted(gold_chunk_ids)) if gold_chunk_ids else ";".join(sorted(gold_doc_names)),
                    "top_score": res.top_score,
                    "gate_passed": "1" if res.gate_passed else "0",
                    "tool_called": res.tool_called,
                    "expected_tool": expected_tool,
                    "tool_route_ok": tool_route_ok,
                    "refused": "1" if res.refused else "0",
                    "citation_ok": "1" if res.citation_ok else "0",
                    "model_answer": res.answer,
                    "retrieval_ms": res.retrieval_ms,
                    "generation_ms": res.generation_ms,
                    "latency_ms": res.latency_ms,
                    "recall_at_k": recall_str,
                    "precision_at_k": prec_str,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "backend_used": res.backend_used,
                    "error_status": res.error_status,
                    "notes": res.notes,
                    "human_correctness": "",
                    "human_faithfulness": "",
                    "human_refusal_ok": "",
                    "human_label": "",
                    "error_type": "",
                }
            )

    raw_csv = out_dir / "raw_run_logs.csv"
    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    raw_json = out_dir / "raw_run_logs.json"
    snapshot = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "docs_dir": str(docs_dir),
        "questions_csv": str(args.questions),
        "suite": args.suite,
        "llm_backend": llm.backend,
        "llm_model": settings.llm_model if llm.backend == "api" else "offline_smoke_test",
        "embed_backend": emb_backend,
        "configs": configs,
        "records": rows,
    }
    raw_json.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

    review_cols = [
        "review_id", "query_id", "category", "should_refuse", "question_preview",
        "retrieved_sources", "model_answer",
        "human_correctness", "human_faithfulness", "human_refusal_ok", "error_type", "reviewer_note",
    ]
    q_map = dict(zip(df_q["query_id"].astype(str), df_q["question"].astype(str)))
    df_rev = df_raw[["query_id", "category", "should_refuse", "retrieved_sources", "model_answer", "experiment_group"]].copy()
    df_rev["question_preview"] = df_rev["query_id"].map(q_map)
    df_rev = df_rev.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_rev["review_id"] = [f"R{i+1:04d}" for i in range(len(df_rev))]
    df_rev[["review_id", "query_id", "experiment_group"]].to_csv(out_dir / "review_key_hidden.csv", index=False, encoding="utf-8-sig")
    for col in ("human_correctness", "human_faithfulness", "human_refusal_ok", "error_type", "reviewer_note"):
        df_rev[col] = ""
    df_rev[review_cols].to_csv(out_dir / "manual_review.csv", index=False, encoding="utf-8-sig")

    print("\n=== 实验运行完成 ===")
    print(f"原始日志 CSV : {raw_csv} ({len(df_raw)} 行)")
    print(f"快照日志 JSON: {raw_json}")
    print(f"盲审打分表   : {out_dir / 'manual_review.csv'}（填好人工列后可用 analyze_results.py 合并统计）")


if __name__ == "__main__":
    main()
