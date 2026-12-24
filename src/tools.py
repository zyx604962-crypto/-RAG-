"""最小可行工具集（对应论文表 2-2），统一返回 {status, data, error_msg}。"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .config import Settings
from .retriever import CourseRetriever


def _ok(data: Any) -> Dict[str, Any]:
    return {"status": "ok", "data": data, "error_msg": ""}


def _err(msg: str) -> Dict[str, Any]:
    return {"status": "error", "data": None, "error_msg": msg}


def is_path_in_whitelist(target: Path, whitelist_dirs: List[Path]) -> bool:
    """校验目标路径是否严格位于白名单目录内，防止路径穿越越界读取。"""
    try:
        resolved = target.resolve()
    except OSError:
        return False
    for wdir in whitelist_dirs:
        try:
            resolved.relative_to(wdir.resolve())
            return True
        except ValueError:
            continue
    return False


class CourseTools:
    def __init__(self, retriever: CourseRetriever, settings: Settings):
        self.retriever = retriever
        self.settings = settings

    def search_course_kb(self, query: str, top_k: int = 3, mode: str = "hybrid") -> Dict[str, Any]:
        """在课程向量/关键词索引中检索证据片段。"""
        if not isinstance(query, str) or not query.strip():
            return _err("参数错误：query 不能为空字符串。")
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            return _err(f"参数错误：top_k 必须为整数，收到 {top_k!r}。")
        if not (1 <= k <= 8):
            return _err(f"参数越界：top_k 须在 1~8 之间，收到 {k}。")

        mode_val = str(mode).strip().lower()
        if mode_val not in ("vector", "bm25", "hybrid"):
            return _err(f"参数错误：mode 须为 vector/bm25/hybrid，收到 {mode!r}。")

        try:
            hits, raw_gate_score = self.retriever.search(query.strip(), top_k=k, mode=mode_val)
            return _ok(
                {
                    "hits": [asdict(h) for h in hits],
                    "raw_gate_score": raw_gate_score,
                    "mode": mode_val,
                    "embed_backend": self.retriever.embedder.backend,
                }
            )
        except Exception as exc:
            return _err(f"检索执行失败：{exc}")

    def lookup_exact_term(self, term: str, max_hits: int = 5) -> Dict[str, Any]:
        """按精确字符串或函数名大小写不敏感扫描课程文本块表。"""
        if not isinstance(term, str) or not term.strip():
            return _err("参数错误：term 不能为空字符串。")
        try:
            limit = max(1, min(int(max_hits), 20))
        except (TypeError, ValueError):
            return _err(f"参数错误：max_hits 必须为整数，收到 {max_hits!r}。")

        needle = term.strip()
        needle_low = needle.lower()
        matches: List[Dict[str, Any]] = []
        total_occ = 0

        for chunk in self.retriever.chunks:
            cnt = chunk.text.lower().count(needle_low)
            if cnt > 0:
                total_occ += cnt
                matches.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "file_name": chunk.file_name,
                        "page_or_section": chunk.page_or_section,
                        "occurrences": cnt,
                        "text": chunk.text,
                    }
                )

        matches.sort(key=lambda x: x["occurrences"], reverse=True)
        return _ok(
            {
                "term": needle,
                "total_occurrences": total_occ,
                "matched_chunks": len(matches),
                "hits": matches[:limit],
            }
        )

    def summarize_eval_csv(self, csv_path: str, group_by: str = "experiment_group") -> Dict[str, Any]:
        """调用 Pandas 对白名单目录内的本地评测 CSV 做基础描述性统计。"""
        if not isinstance(csv_path, str) or not csv_path.strip():
            return _err("参数错误：csv_path 不能为空。")

        raw_p = Path(csv_path.strip())
        # 支持传入纯文件名（默认到 outputs/ 或 data/ 下寻找）
        candidate_paths = [raw_p] if raw_p.is_absolute() else [
            self.settings.project_root / raw_p,
            self.settings.outputs_dir / raw_p,
            self.settings.project_root / "data" / raw_p,
        ]
        target = None
        for p in candidate_paths:
            if p.exists() and p.is_file():
                target = p
                break
        if target is None:
            # 即使不存在也检查路径是否试图穿越白名单
            if not is_path_in_whitelist(candidate_paths[0], self.settings.csv_whitelist_dirs):
                return _err("安全拦截：csv_path 不在允许的白名单目录（outputs/ 或 data/）内。")
            return _err(f"文件不存在：{csv_path}")

        if not is_path_in_whitelist(target, self.settings.csv_whitelist_dirs):
            return _err("安全拦截：csv_path 不在允许的白名单目录（outputs/ 或 data/）内。")
        if target.suffix.lower() != ".csv":
            return _err("参数错误：仅支持读取 .csv 格式文件。")

        try:
            df = pd.read_csv(target, encoding="utf-8-sig")
        except Exception:
            try:
                df = pd.read_csv(target, encoding="utf-8")
            except Exception as exc:
                return _err(f"CSV 读取失败：{exc}")

        if df.empty:
            return _err("CSV 文件为空，无统计数据。")

        missing_count = int(df.isna().sum().sum())
        summary: Dict[str, Any] = {
            "file_name": target.name,
            "row_count": int(len(df)),
            "columns": list(df.columns),
            "missing_cells": missing_count,
        }

        numeric_cols = [c for c in ("latency_ms", "retrieval_ms", "generation_ms", "recall_at_k", "precision_at_k") if c in df.columns]
        if group_by and group_by in df.columns:
            grouped: Dict[str, Dict[str, Any]] = {}
            for key, sub in df.groupby(group_by, dropna=False):
                stats: Dict[str, Any] = {"n": int(len(sub))}
                for col in numeric_cols:
                    vals = pd.to_numeric(sub[col], errors="coerce").dropna()
                    if not vals.empty:
                        stats[f"{col}_mean"] = round(float(vals.mean()), 4)
                        if "ms" in col:
                            stats[f"{col}_median"] = round(float(vals.median()), 1)
                grouped[str(key)] = stats
            summary["group_by"] = group_by
            summary["groups"] = grouped
        else:
            overall: Dict[str, Any] = {}
            for col in numeric_cols:
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if not vals.empty:
                    overall[f"{col}_mean"] = round(float(vals.mean()), 4)
            summary["overall"] = overall

        return _ok(summary)


# OpenAI Function Calling 工具定义（用于后续扩展模型自主选工具）
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_course_kb",
            "description": "在课程知识库中检索与问题最相关的文档片段，适合概念解释、原理对比和课堂内容查证。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户查询句"},
                    "top_k": {"type": "integer", "description": "返回片段数，范围 1~8"},
                    "mode": {"type": "string", "enum": ["vector", "bm25", "hybrid"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_exact_term",
            "description": "按精确关键词、函数名、报错码（如 strcmp、errno 13）扫描课程文本表。",
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {"type": "string", "description": "要精确查找的函数名或术语"},
                    "max_hits": {"type": "integer", "description": "最大返回条数，默认 5"},
                },
                "required": ["term"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_eval_csv",
            "description": "对白名单目录 outputs/ 或 data/ 内的评测 CSV 表做描述性统计（样本数、缺失数、分组均值与耗时中位数）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "csv_path": {"type": "string", "description": "白名单文件名，例如 raw_run_logs.csv"},
                    "group_by": {"type": "string", "description": "分组列名，如 experiment_group 或 category"},
                },
                "required": ["csv_path"],
            },
        },
    },
]
