"""文档解析、文本清洗、章节感知滑动窗口分块与建库质检模块。"""

from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
import re
from typing import Dict, List, Tuple

import pandas as pd


SUPPORTED_EXTS = {".pdf", ".txt", ".md"}


@dataclass
class ChunkRecord:
    doc_id: str
    file_name: str
    page_or_section: str
    chunk_id: str
    section_path: str
    text: str
    char_count: int


@dataclass
class IngestQCItem:
    doc_id: str
    file_name: str
    file_ext: str
    pages_or_sections: int
    raw_chars: int
    clean_chars: int
    valid_char_ratio: float
    dropped_empty_pages: int
    chunk_count: int
    status: str
    note: str


def read_text_with_fallback(path: Path) -> str:
    """按 UTF-8 读取纯文本，失败时回退 GBK/GB18030，减少 Windows 编码报错。"""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def compute_valid_char_ratio(text: str) -> float:
    """计算中文、英文字母与数字占非空白字符的比例，用于拦截乱码或空白扫描页。"""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    valid = sum(
        1
        for ch in non_space
        if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum()
    )
    return round(valid / len(non_space), 4)


def strip_repeated_headers_footers(pages: List[str], min_repeat_ratio: float = 0.6) -> List[str]:
    """当多页 PDF（>=3 页）的首行或末行高频重复时，判定为页眉页脚并剔除。"""
    if len(pages) < 3:
        return pages
    edge_counter: Counter = Counter()
    for p in pages:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if lines:
            edge_counter[lines[0]] += 1
            if len(lines) > 1:
                edge_counter[lines[-1]] += 1

    threshold = max(2, int(len(pages) * min_repeat_ratio))
    noisy_lines = {
        line
        for line, cnt in edge_counter.items()
        if cnt >= threshold and len(line) <= 60
    }
    cleaned_pages: List[str] = []
    for p in pages:
        kept = []
        raw_lines = p.splitlines()
        for idx, raw in enumerate(raw_lines):
            s = raw.strip()
            if s in noisy_lines and (idx == 0 or idx >= len(raw_lines) - 2):
                continue
            if re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", s):
                continue
            if re.fullmatch(r"第\s*\d+\s*页(?:\s*/\s*共\s*\d+\s*页)?", s):
                continue
            kept.append(raw)
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def clean_text_preserve_code(text: str) -> str:
    """温和清洗正文：保留 Markdown 代码块缩进，折叠多余空行与段内硬换行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = re.split(r"(```[\s\S]*?```)", text)
    cleaned_parts: List[str] = []

    for part in parts:
        if part.startswith("```") and part.endswith("```"):
            cleaned_parts.append(part.strip("\n"))
            continue

        part = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", part)
        part = re.sub(r"[ \t]+", " ", part)
        part = re.sub(r"\n{3,}", "\n\n", part)

        lines = [ln.strip() for ln in part.split("\n")]
        merged_lines: List[str] = []
        buf = ""
        for ln in lines:
            if not ln:
                if buf:
                    merged_lines.append(buf)
                    buf = ""
                merged_lines.append("")
                continue
            is_structural = bool(
                re.match(r"^(#{1,6}\s|[-*+]\s|\d+[.)、]\s|\|.*\|)", ln)
            )
            if is_structural:
                if buf:
                    merged_lines.append(buf)
                    buf = ""
                merged_lines.append(ln)
            else:
                if not buf:
                    buf = ln
                elif buf.endswith(("。", "！", "？", "；", "：", ".", "!", "?", ":")):
                    merged_lines.append(buf)
                    buf = ln
                else:
                    sep = " " if (buf[-1].isascii() and buf[-1].isalnum() and ln[0].isascii() and ln[0].isalnum()) else ""
                    buf = buf + sep + ln
        if buf:
            merged_lines.append(buf)

        block = "\n".join(merged_lines)
        block = re.sub(r"\n{3,}", "\n\n", block).strip()
        if block:
            cleaned_parts.append(block)

    return "\n\n".join(cleaned_parts).strip()


def parse_pdf(path: Path, min_valid_ratio: float) -> Tuple[List[Tuple[str, str]], int, int, int, str]:
    """解析 PDF 返回 [(page_label, text), ...], raw_chars, clean_chars, dropped_pages, note。"""
    raw_pages: List[str] = []
    note = ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        for page in reader.pages:
            raw_pages.append(page.extract_text() or "")
        note = "pypdf解析"
    except Exception as exc:
        return [], 0, 0, 0, f"PDF解析失败: {exc}"

    raw_chars = sum(len(p) for p in raw_pages)
    stripped_pages = strip_repeated_headers_footers(raw_pages)
    sections: List[Tuple[str, str]] = []
    dropped = 0
    for idx, p in enumerate(stripped_pages, start=1):
        cleaned = clean_text_preserve_code(p)
        if not cleaned or compute_valid_char_ratio(cleaned) < min_valid_ratio or len(cleaned) < 10:
            dropped += 1
            continue
        sections.append((f"页码:{idx}", cleaned))

    clean_chars = sum(len(txt) for _, txt in sections)
    if len(raw_pages) > 0 and dropped == len(raw_pages):
        note += "；全部页面无效（可能为扫描版 PDF，需 OCR）"
    return sections, raw_chars, clean_chars, dropped, note


def parse_markdown_or_txt(path: Path, min_valid_ratio: float) -> Tuple[List[Tuple[str, str]], int, int, int, str]:
    """解析 Markdown/TXT，保留标题层级路径作为章节标注。"""
    raw = read_text_with_fallback(path)
    raw_chars = len(raw)
    cleaned = clean_text_preserve_code(raw)
    if not cleaned or compute_valid_char_ratio(cleaned) < min_valid_ratio:
        return [], raw_chars, 0, 1, "有效字符占比过低，已跳过"

    if path.suffix.lower() != ".md":
        return [("全文", cleaned)], raw_chars, len(cleaned), 0, "TXT文本读取"

    lines = cleaned.splitlines()
    sections: List[Tuple[str, str]] = []
    heading_stack: List[Tuple[int, str]] = []
    buf: List[str] = []
    in_code = False

    def flush():
        nonlocal buf
        body = "\n".join(buf).strip()
        # Skip heading-only slices, such as a document title without body text.
        non_heading = [x for x in buf if x.strip() and not re.match(r"^#{1,4}\s+", x.strip())]
        if body and non_heading:
            sec_path = " > ".join(title for _, title in heading_stack) or "前言"
            sections.append((sec_path, body))
        buf = []

    for ln in lines:
        if ln.strip().startswith("```"):
            in_code = not in_code
            buf.append(ln)
            continue
        if not in_code:
            m = re.match(r"^(#{1,4})\s+(.*)", ln.strip())
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                heading_stack = [(lv, t) for lv, t in heading_stack if lv < level]
                heading_stack.append((level, title))
                buf.append(ln)
                continue
        buf.append(ln)
    flush()

    clean_chars = sum(len(txt) for _, txt in sections)
    return sections, raw_chars, clean_chars, 0, "Markdown章节解析"


def split_atomic_units(text: str) -> List[str]:
    """把章节文本拆为不可轻易拦腰截断的最小单元（段落、整段代码块、列表块）。"""
    parts = re.split(r"(```[\s\S]*?```)", text)
    units: List[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if part.startswith("```") and part.endswith("```"):
            units.append(part)
            continue
        for para in re.split(r"\n{2,}", part):
            para = para.strip()
            if para:
                units.append(para)
    return units


def sliding_window_chunk(
    text: str,
    chunk_size: int = 400,
    overlap: int = 60,
    section_path: str = "",
) -> List[str]:
    """结合代码块保护与句界优先的滑动窗口切分。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    overlap = max(0, min(overlap, chunk_size // 2))

    prefix = f"[章节: {section_path}]\n" if section_path and section_path not in ("全文", "前言") and not section_path.startswith("页码:") else ""
    effective_limit = max(80, chunk_size - len(prefix))

    units = split_atomic_units(text)
    chunks: List[str] = []
    current = ""

    def emit(piece: str):
        piece = piece.strip()
        if piece:
            chunks.append(prefix + piece if prefix and not piece.startswith("[章节:") else piece)

    for unit in units:
        if len(unit) <= effective_limit:
            candidate = f"{current}\n\n{unit}".strip() if current else unit
            if len(candidate) <= effective_limit:
                current = candidate
            else:
                emit(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
                if tail and not unit.startswith("```") and not tail.startswith("```"):
                    current = f"{tail}\n{unit}"
                    if len(current) > effective_limit + overlap:
                        current = unit
                else:
                    current = unit
        else:
            if current:
                emit(current)
                current = ""
            if unit.startswith("```") and unit.endswith("```"):
                emit(unit)
                continue
            start = 0
            n = len(unit)
            while start < n:
                end = min(n, start + effective_limit)
                if end < n:
                    window = unit[start:end]
                    cut_candidates = [window.rfind(ch) for ch in ("。", "！", "？", "\n", "；", ". ")]
                    best_cut = max(cut_candidates)
                    if best_cut >= int(effective_limit * 0.45):
                        end = start + best_cut + 1
                emit(unit[start:end])
                if end >= n:
                    break
                start = max(start + 1, end - overlap)

    if current:
        emit(current)
    return chunks


def ingest_directory(
    docs_dir: Path,
    chunk_size: int = 400,
    overlap: int = 60,
    min_valid_char_ratio: float = 0.25,
) -> Tuple[List[ChunkRecord], List[IngestQCItem]]:
    """扫描目录中所有 PDF/TXT/MD 文件并生成文本块与质检报告。"""
    if not docs_dir.exists():
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")

    files = sorted(
        [p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    )
    all_chunks: List[ChunkRecord] = []
    qc_items: List[IngestQCItem] = []

    for doc_idx, path in enumerate(files, start=1):
        doc_id = f"D{doc_idx:02d}"
        ext = path.suffix.lower()
        if ext == ".pdf":
            sections, raw_chars, clean_chars, dropped, note = parse_pdf(path, min_valid_char_ratio)
        else:
            sections, raw_chars, clean_chars, dropped, note = parse_markdown_or_txt(path, min_valid_char_ratio)

        doc_chunk_idx = 0
        for sec_label, sec_text in sections:
            pieces = sliding_window_chunk(
                sec_text, chunk_size=chunk_size, overlap=overlap, section_path=sec_label
            )
            for piece in pieces:
                doc_chunk_idx += 1
                chunk_id = f"{doc_id}_C{doc_chunk_idx:03d}"
                all_chunks.append(
                    ChunkRecord(
                        doc_id=doc_id,
                        file_name=path.name,
                        page_or_section=sec_label,
                        chunk_id=chunk_id,
                        section_path=sec_label,
                        text=piece,
                        char_count=len(piece),
                    )
                )

        ratio = compute_valid_char_ratio("".join(t for _, t in sections))
        status = "OK" if doc_chunk_idx > 0 else "WARN_EMPTY"
        qc_items.append(
            IngestQCItem(
                doc_id=doc_id,
                file_name=path.name,
                file_ext=ext,
                pages_or_sections=len(sections) + dropped,
                raw_chars=raw_chars,
                clean_chars=clean_chars,
                valid_char_ratio=ratio,
                dropped_empty_pages=dropped,
                chunk_count=doc_chunk_idx,
                status=status,
                note=note,
            )
        )

    return all_chunks, qc_items


def save_chunks_and_qc(
    chunks: List[ChunkRecord],
    qc_items: List[IngestQCItem],
    out_dir: Path,
) -> Dict[str, Path]:
    """将分块表与建库质检报告落盘（UTF-8-SIG，便于 Excel 正常打开中文）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks_csv = out_dir / "chunks.csv"
    qc_csv = out_dir / "ingest_qc_report.csv"

    df_chunks = pd.DataFrame([asdict(c) for c in chunks])
    df_chunks.to_csv(chunks_csv, index=False, encoding="utf-8-sig")

    df_qc = pd.DataFrame([asdict(q) for q in qc_items])
    df_qc.to_csv(qc_csv, index=False, encoding="utf-8-sig")

    return {"chunks_csv": chunks_csv, "qc_csv": qc_csv}


def load_chunks(chunks_csv: Path) -> List[ChunkRecord]:
    df = pd.read_csv(chunks_csv, encoding="utf-8-sig").fillna("")
    return [
        ChunkRecord(
            doc_id=str(row["doc_id"]),
            file_name=str(row["file_name"]),
            page_or_section=str(row["page_or_section"]),
            chunk_id=str(row["chunk_id"]),
            section_path=str(row.get("section_path", "")),
            text=str(row["text"]),
            char_count=int(row["char_count"]),
        )
        for _, row in df.iterrows()
    ]
