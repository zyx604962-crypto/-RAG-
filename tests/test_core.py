"""基础单元测试：验证切分、BM25、工具参数校验、白名单防越界与引用正则。"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import STANDARD_REFUSAL, get_settings
from src.ingest import ingest_directory, sliding_window_chunk
from src.llm_client import LLMClient
from src.retriever import CourseRetriever
from src.skill_router import CourseSkillRouter, verify_citations
from src.tools import CourseTools


class TestCorePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = get_settings()
        cls.chunks, cls.qc = ingest_directory(cls.settings.sample_docs_dir, chunk_size=300, overlap=50)
        cls.retriever = CourseRetriever(cls.chunks, settings=cls.settings, embed_backend="offline")
        cls.tools = CourseTools(cls.retriever, settings=cls.settings)

    def test_sample_docs_ingested(self):
        self.assertGreaterEqual(len(self.qc), 3)
        self.assertGreater(len(self.chunks), 3)

    def test_code_block_not_broken_when_fits(self):
        sample = "定义如下：\n\n```python\ndef add(a, b):\n    return a + b\n```\n\n结束。"
        pieces = sliding_window_chunk(sample, chunk_size=200, overlap=30, section_path="测试")
        self.assertTrue(any("def add(a, b):" in p and "```" in p for p in pieces))

    def test_tool_validation_top_k_bounds(self):
        res_bad = self.tools.search_course_kb("指针", top_k=20, mode="hybrid")
        self.assertEqual(res_bad["status"], "error")
        res_ok = self.tools.search_course_kb("指针", top_k=3, mode="bm25")
        self.assertEqual(res_ok["status"], "ok")
        self.assertLessEqual(len(res_ok["data"]["hits"]), 3)

    def test_tool_path_traversal_blocked(self):
        res = self.tools.summarize_eval_csv("../../etc/passwd")
        self.assertEqual(res["status"], "error")
        self.assertIn("白名单", res["error_msg"])

    def test_exact_term_lookup(self):
        res = self.tools.lookup_exact_term("deepcopy")
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(res["data"]["total_occurrences"], 1)

    def test_low_score_exact_term_uses_matching_evidence(self):
        router = CourseSkillRouter(
            self.retriever,
            self.tools,
            LLMClient(settings=self.settings, backend="offline"),
            settings=self.settings,
        )
        res = router.answer(
            "course notes 中哪里提到了 deepcopy 函数？",
            prompt_version="P2",
            retrieval_mode="hybrid",
            top_k=3,
            use_tools=False,
        )
        self.assertTrue(res.gate_passed)
        self.assertIn("deepcopy", res.evidence_hits[0].text.lower())

    def test_offline_mock_reports_no_api_tokens(self):
        response = LLMClient(settings=self.settings, backend="offline").generate(
            "system", "user", "P2", "deepcopy", []
        )
        self.assertEqual(response.prompt_tokens, 0)
        self.assertEqual(response.completion_tokens, 0)
        self.assertEqual(response.backend_used, "offline_smoke_test")

    def test_citation_verification(self):
        self.assertTrue(verify_citations("结论在此 [片段1]。", 3))
        self.assertFalse(verify_citations("结论在此 [片段5]。", 3))
        self.assertFalse(verify_citations("没有任何编号引用。", 3))
        self.assertTrue(verify_citations(STANDARD_REFUSAL, 3))


if __name__ == "__main__":
    unittest.main()
