"""集中管理路径、模型、检索阈值与评测权重配置。"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import List


def load_dotenv_safe(env_path: Path) -> None:
    """尽量使用 python-dotenv 读取 .env；未安装时提供轻量兜底解析。"""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv_safe(PROJECT_ROOT / ".env")

STANDARD_REFUSAL = "当前课程资料中未找到足够依据回答该问题，建议查阅相关章节或补充文档。"


@dataclass
class Settings:
    project_root: Path = PROJECT_ROOT
    docs_dir: Path = PROJECT_ROOT / "data" / "docs"
    sample_docs_dir: Path = PROJECT_ROOT / "data" / "sample_docs"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    outputs_dir: Path = PROJECT_ROOT / "outputs"

    # 允许 summarize_eval_csv 读取的白名单目录
    csv_whitelist_dirs: List[Path] = field(
        default_factory=lambda: [
            PROJECT_ROOT / "outputs",
            PROJECT_ROOT / "data",
        ]
    )

    # 文档清洗与分块默认值
    min_valid_char_ratio: float = 0.25
    default_chunk_size: int = 400
    default_overlap: int = 60
    default_top_k: int = 3
    max_tool_calls: int = 2

    # LLM 接口配置（OpenAI 兼容格式）
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    llm_model: str = os.getenv("LLM_MODEL", "qwen-plus")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "45"))
    enable_thinking: bool = os.getenv("LLM_ENABLE_THINKING", "false").lower() == "true"

    # Embedding 配置：auto | local_bge | api | offline_tfidf
    embed_backend: str = os.getenv("EMBED_BACKEND", "auto")
    local_embed_model: str = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
    embed_api_key: str = os.getenv("EMBED_API_KEY", os.getenv("LLM_API_KEY", ""))
    embed_base_url: str = os.getenv(
        "EMBED_BASE_URL",
        os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    )
    embed_api_model: str = os.getenv("EMBED_API_MODEL", "text-embedding-v3")

    # 拒答门控阈值必须按语料和检索后端校准；BM25 使用原始分数，不是余弦相似度。
    # 下列默认值按随包示例集和 requirements.txt 中的检索实现校准。
    sim_threshold_vector: float = float(os.getenv("SIM_THRESHOLD_VECTOR", "0.70"))
    sim_threshold_tfidf: float = float(os.getenv("SIM_THRESHOLD_TFIDF", "0.19"))
    sim_threshold_bm25: float = float(os.getenv("SIM_THRESHOLD_BM25", "2.9420"))
    sim_threshold_bm25_builtin: float = float(os.getenv("SIM_THRESHOLD_BM25_BUILTIN", "12.0"))

    # 综合评分公式权重（与论文公式3一致）
    w_recall: float = 0.20
    w_correctness: float = 0.25
    w_faithfulness: float = 0.30
    w_refusal: float = 0.15
    w_speed: float = 0.10
    latency_max_s: float = 10.0

    # API 参考单价（元 / 百万 Token，仅用于本地费用估算日志，实际以账单为准）
    price_in_per_m: float = float(os.getenv("PRICE_IN_PER_M", "0.8"))
    price_out_per_m: float = float(os.getenv("PRICE_OUT_PER_M", "2.0"))


def get_settings() -> Settings:
    return Settings()
