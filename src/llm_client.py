"""大模型调用封装：支持 OpenAI 兼容 API 与零联网离线烟雾测试后端。"""

from dataclasses import dataclass
import re
import time
from typing import List

from .config import Settings, STANDARD_REFUSAL
from .retriever import RetrievalHit


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    generation_ms: float
    backend_used: str
    error_msg: str = ""


class LLMClient:
    def __init__(self, settings: Settings, backend: str = "auto"):
        self.settings = settings
        req = (backend or "auto").lower()
        if req == "offline":
            self.backend = "offline_mock"
        elif req == "api":
            self.backend = "api"
        else:
            self.backend = "api" if settings.llm_api_key else "offline_mock"
        self._client = None

    def _ensure_api_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_s,
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        question: str,
        hits: List[RetrievalHit],
    ) -> LLMResponse:
        t0 = time.perf_counter()
        if self.backend == "offline_mock":
            text = self._offline_extractive_reply(prompt_version, question, hits)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                text=text,
                # The extractive smoke-test backend does not tokenize or call an API.
                # Leave token usage at zero so summaries cannot imply billable tokens.
                prompt_tokens=0,
                completion_tokens=0,
                generation_ms=round(elapsed, 2),
                backend_used="offline_smoke_test",
            )

        try:
            self._ensure_api_client()
            extra_body = {}
            if not self.settings.enable_thinking and "dashscope" in self.settings.llm_base_url:
                extra_body["enable_thinking"] = False

            kwargs = dict(
                model=self.settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.settings.llm_temperature,
            )
            if extra_body:
                kwargs["extra_body"] = extra_body

            resp = self._client.chat.completions.create(**kwargs)
            elapsed = (time.perf_counter() - t0) * 1000.0
            content = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            return LLMResponse(
                text=content,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                generation_ms=round(elapsed, 2),
                backend_used=f"api:{self.settings.llm_model}",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                text="",
                prompt_tokens=0,
                completion_tokens=0,
                generation_ms=round(elapsed, 2),
                backend_used=f"api:{self.settings.llm_model}",
                error_msg=str(exc),
            )

    @staticmethod
    def _offline_extractive_reply(prompt_version: str, question: str, hits: List[RetrievalHit]) -> str:
        """确定性离线摘录回复，仅用于验证检索->提示词->引用正则->日志导出的程序链路是否畅通。"""
        v = prompt_version.upper()
        if v == "P0":
            return "[离线烟雾测试] 当前未连接 LLM API，P0 基线模式无外部检索上下文，请配置 .env 后重跑以获取真实模型回复。"
        if not hits:
            return STANDARD_REFUSAL

        top = hits[0]
        cleaned_body = re.sub(r"^\[章节:[^\]]+\]\s*", "", top.text).strip()
        snippet = cleaned_body.replace("\n", " ")
        if len(snippet) > 120:
            snippet = snippet[:120] + "…"
        if v == "P1":
            return f"[离线烟雾测试-基础摘录] 根据资料可参考：{snippet}"
        return (
            f"结论摘要：[离线烟雾测试-摘录预览] {snippet} [片段1]\n"
            f"依据出处：[片段1] {top.file_name}（{top.page_or_section}）"
        )
