"""检索模块：支持 BM25 关键词、向量语义（local BGE / API / offline TF-IDF）与混合检索。"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np

from .config import Settings
from .ingest import ChunkRecord


def tokenize_zh_en(text: str) -> List[str]:
    """优先使用 jieba 中文分词；未安装时退回中文单/二元组 + 英文单词切分。"""
    text_low = text.lower()
    try:
        import jieba
        jieba.setLogLevel(60)
        tokens = [
            t.strip()
            for t in jieba.lcut(text_low)
            if t.strip() and re.search(r"[\u4e00-\u9fffa-z0-9_]", t)
        ]
        return tokens
    except ImportError:
        pass

    tokens: List[str] = []
    for m in re.findall(r"[a-z0-9_]+", text_low):
        tokens.append(m)
    for seg in re.findall(r"[\u4e00-\u9fff]+", text_low):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(list(seg))
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class LightweightBM25:
    """优先使用 rank_bm25；未安装时使用等价的纯 Python BM25Okapi 实现。"""

    def __init__(self, corpus_texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.tokenized_docs = [tokenize_zh_en(t) for t in corpus_texts]
        self.k1 = k1
        self.b = b
        self.impl_name = "builtin_bm25"
        self._rank_bm25 = None

        try:
            from rank_bm25 import BM25Okapi
            self._rank_bm25 = BM25Okapi(self.tokenized_docs, k1=k1, b=b)
            self.impl_name = "rank_bm25"
        except ImportError:
            self.doc_count = len(self.tokenized_docs)
            self.doc_lens = [len(d) for d in self.tokenized_docs]
            self.avgdl = (sum(self.doc_lens) / self.doc_count) if self.doc_count else 1.0
            df: Dict[str, int] = {}
            self.tf_list: List[Dict[str, int]] = []
            for doc in self.tokenized_docs:
                tf: Dict[str, int] = {}
                for tok in doc:
                    tf[tok] = tf.get(tok, 0) + 1
                self.tf_list.append(tf)
                for tok in tf.keys():
                    df[tok] = df.get(tok, 0) + 1
            self.idf: Dict[str, float] = {}
            for tok, freq in df.items():
                self.idf[tok] = math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize_zh_en(query)
        if not self.tokenized_docs or not q_tokens:
            return np.zeros(len(self.tokenized_docs), dtype=np.float32)
        if self._rank_bm25 is not None:
            scores = np.array(self._rank_bm25.get_scores(q_tokens), dtype=np.float32)
            return np.maximum(scores, 0.0)

        scores = np.zeros(self.doc_count, dtype=np.float32)
        for i, tf in enumerate(self.tf_list):
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            s = 0.0
            for tok in q_tokens:
                if tok in tf:
                    f = tf[tok]
                    s += self.idf.get(tok, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores


@dataclass
class RetrievalHit:
    rank: int
    chunk_id: str
    doc_id: str
    file_name: str
    page_or_section: str
    score: float
    vector_score: float
    bm25_score: float
    text: str


class EmbeddingProvider:
    """支持 local_bge / api / offline_tfidf 三种向量化后端。"""

    def __init__(self, settings: Settings, requested_backend: str = "auto"):
        self.settings = settings
        self.backend = self._resolve_backend(requested_backend)
        self._st_model = None
        self._tfidf_vectorizer = None
        self._vocab_fitted = False
        self._client = None

    def _resolve_backend(self, requested: str) -> str:
        req = (requested or self.settings.embed_backend or "auto").lower()
        if req in ("offline", "offline_tfidf"):
            return "offline_tfidf"
        if req == "local_bge":
            return "local_bge"
        if req == "api":
            return "api"
        try:
            import sentence_transformers  # noqa: F401
            return "local_bge"
        except ImportError:
            if self.settings.embed_api_key:
                return "api"
            return "offline_tfidf"

    def _init_local_bge(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.settings.local_embed_model)

    def _init_api(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.settings.embed_api_key,
                base_url=self.settings.embed_base_url,
                timeout=self.settings.llm_timeout_s,
            )

    def fit_and_encode_docs(self, texts: List[str]) -> np.ndarray:
        if self.backend == "local_bge":
            self._init_local_bge()
            vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(vecs, dtype=np.float32)

        if self.backend == "api":
            self._init_api()
            all_vecs: List[List[float]] = []
            batch_size = 20
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                resp = self._client.embeddings.create(
                    model=self.settings.embed_api_model,
                    input=batch,
                )
                all_vecs.extend([item.embedding for item in resp.data])
            arr = np.asarray(all_vecs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.maximum(norms, 1e-12)

        from sklearn.feature_extraction.text import TfidfVectorizer
        self._tfidf_vectorizer = TfidfVectorizer(
            tokenizer=tokenize_zh_en,
            token_pattern=None,
            lowercase=True,
            sublinear_tf=True,
        )
        mat = self._tfidf_vectorizer.fit_transform(texts)
        self._vocab_fitted = True
        arr = mat.toarray().astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def encode_query(self, query: str) -> np.ndarray:
        if self.backend == "local_bge":
            self._init_local_bge()
            v = self._st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v[0], dtype=np.float32)

        if self.backend == "api":
            self._init_api()
            resp = self._client.embeddings.create(
                model=self.settings.embed_api_model,
                input=[query],
            )
            arr = np.asarray(resp.data[0].embedding, dtype=np.float32)
            return arr / max(float(np.linalg.norm(arr)), 1e-12)

        if not self._vocab_fitted or self._tfidf_vectorizer is None:
            raise RuntimeError("TF-IDF 向量器尚未在文档语料上拟合")
        arr = self._tfidf_vectorizer.transform([query]).toarray()[0].astype(np.float32)
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr


class CourseRetriever:
    """统一管理本地知识库的向量索引、BM25 索引、混合检索与去重。"""

    def __init__(
        self,
        chunks: List[ChunkRecord],
        settings: Settings,
        embed_backend: str = "auto",
        hybrid_alpha: float = 0.65,
    ):
        self.chunks = chunks
        self.settings = settings
        self.hybrid_alpha = hybrid_alpha
        self.corpus_texts = [c.text for c in chunks]
        self.bm25 = LightweightBM25(self.corpus_texts)
        self.embedder = EmbeddingProvider(settings, requested_backend=embed_backend)
        self.doc_vectors = (
            self.embedder.fit_and_encode_docs(self.corpus_texts)
            if chunks
            else np.zeros((0, 1), dtype=np.float32)
        )

        self.vector_engine = "numpy_cosine"
        self._faiss_index = None
        if chunks:
            try:
                import faiss
                dim = self.doc_vectors.shape[1]
                idx = faiss.IndexFlatIP(dim)
                idx.add(self.doc_vectors.astype(np.float32))
                self._faiss_index = idx
                self.vector_engine = "faiss_flat_ip"
            except ImportError:
                pass

    def save_index(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "doc_vectors.npy", self.doc_vectors)
        meta = {
            "embed_backend": self.embedder.backend,
            "vector_engine": self.vector_engine,
            "bm25_impl": self.bm25.impl_name,
            "chunk_count": len(self.chunks),
            "vector_dim": int(self.doc_vectors.shape[1]) if self.doc_vectors.ndim == 2 and len(self.chunks) else 0,
            "local_embed_model": self.settings.local_embed_model,
            "embed_api_model": self.settings.embed_api_model,
        }
        (index_dir / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _vector_scores(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        qv = self.embedder.encode_query(query).astype(np.float32)
        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(qv.reshape(1, -1), len(self.chunks))
            out = np.zeros(len(self.chunks), dtype=np.float32)
            for s, idx in zip(sims[0], idxs[0]):
                if idx >= 0:
                    out[idx] = float(s)
            return out
        return (self.doc_vectors @ qv).astype(np.float32)

    @staticmethod
    def _minmax_norm(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        mx = float(np.max(arr))
        mn = float(np.min(arr))
        if mx - mn < 1e-9:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn)

    def default_threshold_for_mode(self, mode: str) -> float:
        if mode == "bm25":
            if self.bm25.impl_name == "builtin_bm25":
                return self.settings.sim_threshold_bm25_builtin
            return self.settings.sim_threshold_bm25
        if self.embedder.backend == "offline_tfidf":
            return self.settings.sim_threshold_tfidf
        return self.settings.sim_threshold_vector

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> Tuple[List[RetrievalHit], float]:
        if not self.chunks or not query.strip():
            return [], 0.0

        top_k = max(1, min(int(top_k), 8))
        mode = mode.lower()
        vec_scores = self._vector_scores(query) if mode in ("vector", "hybrid") else np.zeros(len(self.chunks), dtype=np.float32)
        bm25_scores = self.bm25.get_scores(query) if mode in ("bm25", "hybrid") else np.zeros(len(self.chunks), dtype=np.float32)

        if mode == "vector":
            rank_scores = vec_scores
            raw_gate_score = float(np.max(vec_scores))
        elif mode == "bm25":
            rank_scores = bm25_scores
            raw_gate_score = float(np.max(bm25_scores))
        elif mode == "hybrid":
            bm25_max = float(np.max(bm25_scores))
            vec_max = float(np.max(vec_scores))
            if bm25_max < 1e-6:
                rank_scores = vec_scores
                raw_gate_score = vec_max
            else:
                v_norm = self._minmax_norm(vec_scores)
                b_norm = self._minmax_norm(bm25_scores)
                rank_scores = self.hybrid_alpha * v_norm + (1.0 - self.hybrid_alpha) * b_norm
                raw_gate_score = vec_max
        else:
            raise ValueError(f"不支持的检索模式: {mode}，可选 vector / bm25 / hybrid")

        order = np.argsort(-rank_scores)
        hits: List[RetrievalHit] = []
        seen_signatures = set()

        for idx in order:
            c = self.chunks[int(idx)]
            sig = re.sub(r"\s+", "", c.text)[:80]
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            hits.append(
                RetrievalHit(
                    rank=len(hits) + 1,
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    file_name=c.file_name,
                    page_or_section=c.page_or_section,
                    score=round(float(rank_scores[idx]), 4),
                    vector_score=round(float(vec_scores[idx]), 4),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    text=c.text,
                )
            )
            if len(hits) >= top_k:
                break

        return hits, round(raw_gate_score, 4)


def format_evidence_block(hits: List[RetrievalHit]) -> str:
    """按论文 2.4.2 规范拼装证据编号与来源标签。"""
    lines: List[str] = []
    for i, h in enumerate(hits, start=1):
        lines.append(f"[片段{i} | 文件: {h.file_name} | {h.page_or_section}]\n{h.text}")
    return "\n\n".join(lines)
