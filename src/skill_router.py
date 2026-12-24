"""轻型 Agent 路由、Skill 任务卡封装、参数兜底与引用格式后处理检查。"""

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional

from .config import Settings, STANDARD_REFUSAL
from .llm_client import LLMClient
from .prompts import build_prompt
from .retriever import CourseRetriever, RetrievalHit, format_evidence_block
from .tools import CourseTools


CITATION_PATTERN = re.compile(r"\[片段(\d+)\]")


def verify_citations(answer: str, num_evidence: int) -> bool:
    """
    后处理校验：
    - 若为标准拒答句，直接视作格式合规；
    - 否则必须至少包含一个合法编号范围内的 [片段n]。
    """
    if not answer:
        return False
    if STANDARD_REFUSAL in answer or "未找到足够依据" in answer:
        return True
    found = [int(m.group(1)) for m in CITATION_PATTERN.finditer(answer)]
    if not found:
        return False
    return all(1 <= idx <= max(1, num_evidence) for idx in found)


@dataclass
class AssistantResult:
    question: str
    prompt_version: str
    retrieval_mode: str
    tool_called: str
    tool_calls_count: int
    top_score: float
    gate_passed: bool
    refused: bool
    citation_ok: bool
    evidence_hits: List[RetrievalHit] = field(default_factory=list)
    answer: str = ""
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend_used: str = ""
    error_status: str = "ok"
    notes: str = ""


class CourseSkillRouter:
    """把流程检查和硬限制留在确定性 Python 代码里，单轮最多调用 2 次工具。"""

    def __init__(
        self,
        retriever: CourseRetriever,
        tools: CourseTools,
        llm: LLMClient,
        settings: Settings,
    ):
        self.retriever = retriever
        self.tools = tools
        self.llm = llm
        self.settings = settings

    @staticmethod
    def _extract_csv_filename(question: str) -> Optional[str]:
        m = re.search(r"([A-Za-z0-9_\-./\\]+\.csv)", question)
        return m.group(1) if m else None

    @staticmethod
    def _extract_exact_term(question: str) -> Optional[str]:
        quoted = re.search(r"[“\"'`]([^”\"'`]{2,32})[”\"'`]", question)
        if quoted and re.search(r"查找|出现|精确|哪一页|位置|搜索|函数|报错|代码|含", question):
            return quoted.group(1).strip()
        code_term = re.search(
            r"\b(errno\s*\d+|[a-zA-Z_][a-zA-Z0-9_]*\(\)|[a-z]+_[a-z0-9_]+|strcmp|malloc|deepcopy|copy\.copy|R-value|K-means|Dropout|BM25|FAISS)\b",
            question,
            re.I,
        )
        if code_term and re.search(r"精确|函数|报错|哪里|哪一页|用法|定义|位置|参数|提到", question):
            return code_term.group(1).replace("()", "").strip()
        return None

    def plan_tool(self, question: str) -> Dict[str, Any]:
        """确定性意图路由（可解释、零额外 API 费用）。"""
        csv_name = self._extract_csv_filename(question)
        if csv_name or re.search(r"(统计|汇总|平均耗时|中位数|缺失数).*(csv|表|日志|eval)", question, re.I):
            group_by = "category" if "类别" in question else "experiment_group"
            return {
                "tool": "summarize_eval_csv",
                "args": {"csv_path": csv_name or "raw_run_logs.csv", "group_by": group_by},
            }

        exact_term = self._extract_exact_term(question)
        if exact_term:
            return {
                "tool": "lookup_exact_term",
                "args": {"term": exact_term, "max_hits": 5},
            }

        return {
            "tool": "search_course_kb",
            "args": {"query": question, "top_k": self.settings.default_top_k, "mode": "hybrid"},
        }

    def answer(
        self,
        question: str,
        prompt_version: str = "P2",
        retrieval_mode: str = "hybrid",
        top_k: int = 3,
        use_tools: bool = False,
        score_threshold: Optional[float] = None,
    ) -> AssistantResult:
        t_start = time.perf_counter()
        q = (question or "").strip()
        if not q or len(q) < 2:
            return AssistantResult(
                question=q,
                prompt_version=prompt_version,
                retrieval_mode=retrieval_mode,
                tool_called="none",
                tool_calls_count=0,
                top_score=0.0,
                gate_passed=False,
                refused=True,
                citation_ok=True,
                answer="输入问题过短或为空，请补充课程相关关键词后再试。",
                error_status="invalid_input",
            )

        pv = prompt_version.upper()
        if pv == "P0":
            sys_p, usr_p = build_prompt("P0", q, "")
            llm_resp = self.llm.generate(sys_p, usr_p, "P0", q, [])
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            refused = (STANDARD_REFUSAL in llm_resp.text) or ("未找到足够依据" in llm_resp.text)
            return AssistantResult(
                question=q,
                prompt_version="P0",
                retrieval_mode="none",
                tool_called="none",
                tool_calls_count=0,
                top_score=0.0,
                gate_passed=True,
                refused=refused,
                citation_ok=False,
                answer=llm_resp.text or f"[生成失败] {llm_resp.error_msg}",
                retrieval_ms=0.0,
                generation_ms=llm_resp.generation_ms,
                latency_ms=total_ms,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                backend_used=llm_resp.backend_used,
                error_status="ok" if not llm_resp.error_msg else "llm_error",
                notes=llm_resp.error_msg,
            )

        t_ret0 = time.perf_counter()
        hits: List[RetrievalHit] = []
        top_score = 0.0
        tool_names_used: List[str] = []
        tool_calls_count = 0
        notes_list: List[str] = []

        if use_tools or pv == "P2+T":
            plan = self.plan_tool(q)
            tname = plan["tool"]
            targs = plan["args"]

            if tname == "summarize_eval_csv" and tool_calls_count < self.settings.max_tool_calls:
                res = self.tools.summarize_eval_csv(**targs)
                tool_names_used.append(tname)
                tool_calls_count += 1
                ret_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
                if res["status"] == "ok":
                    summary_txt = self._format_csv_summary(res["data"])
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    return AssistantResult(
                        question=q,
                        prompt_version=pv,
                        retrieval_mode=retrieval_mode,
                        tool_called=tname,
                        tool_calls_count=tool_calls_count,
                        top_score=1.0,
                        gate_passed=True,
                        refused=False,
                        citation_ok=True,
                        answer=summary_txt,
                        retrieval_ms=ret_ms,
                        generation_ms=0.0,
                        latency_ms=total_ms,
                        backend_used="local_pandas_tool",
                    )
                else:
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                    return AssistantResult(
                        question=q,
                        prompt_version=pv,
                        retrieval_mode=retrieval_mode,
                        tool_called=tname,
                        tool_calls_count=tool_calls_count,
                        top_score=0.0,
                        gate_passed=False,
                        refused=True,
                        citation_ok=True,
                        answer=f"统计工具未能执行：{res['error_msg']}",
                        retrieval_ms=ret_ms,
                        latency_ms=total_ms,
                        backend_used="local_pandas_tool",
                        error_status="tool_error",
                        notes=res["error_msg"],
                    )

            if tname == "lookup_exact_term" and tool_calls_count < self.settings.max_tool_calls:
                res_exact = self.tools.lookup_exact_term(**targs)
                tool_names_used.append(tname)
                tool_calls_count += 1
                if res_exact["status"] == "ok" and res_exact["data"]["hits"]:
                    for idx, item in enumerate(res_exact["data"]["hits"][:top_k], start=1):
                        hits.append(
                            RetrievalHit(
                                rank=idx,
                                chunk_id=item["chunk_id"],
                                doc_id=item["chunk_id"].split("_")[0],
                                file_name=item["file_name"],
                                page_or_section=item["page_or_section"],
                                score=1.0,
                                vector_score=0.0,
                                bm25_score=float(item["occurrences"]),
                                text=item["text"],
                            )
                        )
                    top_score = 1.0
                    notes_list.append(f"精确命中 {res_exact['data']['total_occurrences']} 次")
                else:
                    notes_list.append("精确工具未命中，回退课程检索")

            if not hits and tool_calls_count < self.settings.max_tool_calls:
                res_kb = self.tools.search_course_kb(query=q, top_k=top_k, mode=retrieval_mode)
                tool_names_used.append("search_course_kb")
                tool_calls_count += 1
                if res_kb["status"] == "ok":
                    hits = [RetrievalHit(**h) for h in res_kb["data"]["hits"]]
                    top_score = float(res_kb["data"]["raw_gate_score"])
                else:
                    notes_list.append(res_kb["error_msg"])
        else:
            hits, top_score = self.retriever.search(q, top_k=top_k, mode=retrieval_mode)
            tool_names_used.append("search_direct")

        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)
        threshold = (
            score_threshold
            if score_threshold is not None
            else self.retriever.default_threshold_for_mode(retrieval_mode)
        )
        gate_passed = bool(hits) and (top_score >= threshold)
        if not gate_passed:
            exact_term = self._extract_exact_term(q)
            if exact_term:
                term_pattern = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(exact_term)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                )
                exact_hits = [hit for hit in hits if term_pattern.search(hit.text)]
                if exact_hits:
                    hits = exact_hits + [hit for hit in hits if not term_pattern.search(hit.text)]
                    for rank, hit in enumerate(hits, start=1):
                        hit.rank = rank
                    gate_passed = True
                    notes_list.append(f"分数低于阈值，但证据片段精确命中术语 {exact_term}")

        if pv in ("P2", "P2+T") and not gate_passed:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return AssistantResult(
                question=q,
                prompt_version=pv,
                retrieval_mode=retrieval_mode,
                tool_called="+".join(tool_names_used) or "none",
                tool_calls_count=tool_calls_count,
                top_score=top_score,
                gate_passed=False,
                refused=True,
                citation_ok=True,
                evidence_hits=hits,
                answer=STANDARD_REFUSAL,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                latency_ms=total_ms,
                backend_used="threshold_gate",
                notes=f"最高分 {top_score:.4f} < 阈值 {threshold:.4f}，已跳过生成",
            )

        evidence_text = format_evidence_block(hits)
        sys_p, usr_p = build_prompt(pv, q, evidence_text)
        llm_resp = self.llm.generate(sys_p, usr_p, pv, q, hits)
        answer_text = llm_resp.text or f"[生成失败] {llm_resp.error_msg}"
        refused = (STANDARD_REFUSAL in answer_text) or ("未找到足够依据" in answer_text)
        cit_ok = verify_citations(answer_text, len(hits))
        if pv in ("P2", "P2+T") and not cit_ok and not llm_resp.error_msg:
            notes_list.append("后处理检查：缺少合法 [片段n] 引用标注")

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return AssistantResult(
            question=q,
            prompt_version=pv,
            retrieval_mode=retrieval_mode,
            tool_called="+".join(tool_names_used) or "none",
            tool_calls_count=tool_calls_count,
            top_score=top_score,
            gate_passed=gate_passed,
            refused=refused,
            citation_ok=cit_ok,
            evidence_hits=hits,
            answer=answer_text,
            retrieval_ms=retrieval_ms,
            generation_ms=llm_resp.generation_ms,
            latency_ms=total_ms,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            backend_used=llm_resp.backend_used,
            error_status="ok" if not llm_resp.error_msg else "llm_error",
            notes="；".join(notes_list + ([llm_resp.error_msg] if llm_resp.error_msg else [])),
        )

    @staticmethod
    def _format_csv_summary(data: Dict[str, Any]) -> str:
        lines = [
            f"结论摘要：已完成对 `{data['file_name']}` 的描述性统计（总行数 {data['row_count']}，缺失单元格 {data['missing_cells']}）。"
        ]
        if "groups" in data:
            lines.append(f"分组字段：{data['group_by']}")
            for g, stats in data["groups"].items():
                parts = [f"{k}={v}" for k, v in stats.items()]
                lines.append(f"- {g}: " + ", ".join(parts))
        elif "overall" in data:
            parts = [f"{k}={v}" for k, v in data["overall"].items()]
            lines.append("- 全局均值: " + ", ".join(parts))
        lines.append(f"依据出处：[本地工具 summarize_eval_csv -> {data['file_name']}]")
        return "\n".join(lines)
