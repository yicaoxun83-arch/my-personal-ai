"""本地个人知识库解析、分块与混合检索模块（无需外部向量数据库）。"""

from __future__ import annotations

import io
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import DB_PATH, ensure_directories

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".py",
    ".js",
    ".ts",
    ".json",
    ".csv",
    ".yaml",
    ".yml",
    ".log",
    ".html",
    ".htm",
    ".docx",
}


@dataclass
class KnowledgeDocument:
    id: int
    filename: str
    file_type: str
    char_count: int
    chunk_count: int
    created_at: str


@dataclass
class SearchResult:
    doc_id: int
    filename: str
    chunk_index: int
    content: str
    score: float


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """从上传文件字节流中提取纯文本。"""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"暂不支持 {ext or '未知'} 格式。当前支持：{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".docx":
        return _extract_docx_text(raw_bytes)

    text = _decode_text(raw_bytes)
    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
    return text


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_docx_text(raw_bytes: bytes) -> str:
    """使用标准库解析 .docx 的 word/document.xml。"""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("无效的 .docx 文件：缺少 word/document.xml")
        xml_bytes = archive.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for para in root.findall(".//w:p", ns):
        texts = [node.text for node in para.findall(".//w:t", ns) if node.text]
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def split_text_into_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[str]:
    """按段落优先、滑动窗口兜底的方式将文本切分为语义尽量完整的片段。"""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            step = max(1, chunk_size - overlap)
            while start < len(para):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += step
            continue

        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n{para}".strip() if tail and len(tail) + len(para) + 1 <= chunk_size else para

    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    """基于 SQLite + TF-IDF 混合检索的本地个人知识库。"""

    def __init__(self, db_path: Path | None = None) -> None:
        ensure_directories()
        self.db_path = db_path or DB_PATH
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES kb_documents(id) ON DELETE CASCADE
                );
                """
            )

    def add_document(self, filename: str, text: str) -> KnowledgeDocument:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("文档内容为空，无法加入知识库")

        chunks = split_text_into_chunks(cleaned)
        if not chunks:
            raise ValueError("未能切分出有效文本片段")

        file_type = Path(filename).suffix.lower() or ".txt"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO kb_documents (filename, file_type, char_count, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (filename, file_type, len(cleaned), len(chunks), now),
            )
            doc_id = int(cursor.lastrowid)
            conn.executemany(
                "INSERT INTO kb_chunks (doc_id, chunk_index, content) VALUES (?, ?, ?)",
                [(doc_id, idx, chunk) for idx, chunk in enumerate(chunks)],
            )

        return KnowledgeDocument(
            id=doc_id,
            filename=filename,
            file_type=file_type,
            char_count=len(cleaned),
            chunk_count=len(chunks),
            created_at=now,
        )

    def list_documents(self) -> list[KnowledgeDocument]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, file_type, char_count, chunk_count, created_at
                FROM kb_documents
                ORDER BY id DESC
                """
            ).fetchall()
        return [
            KnowledgeDocument(
                id=row["id"],
                filename=row["filename"],
                file_type=row["file_type"],
                char_count=row["char_count"],
                chunk_count=row["chunk_count"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_document(self, doc_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_documents WHERE id = ?", (doc_id,))

    def get_document_chunks(self, doc_id: int) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT content FROM kb_chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                (doc_id,),
            ).fetchall()
        return [row["content"] for row in rows]

    def search(self, query: str, top_k: int = 4, min_score: float = 0.05) -> list[SearchResult]:
        q = query.strip()
        if not q:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.doc_id, d.filename, c.chunk_index, c.content
                FROM kb_chunks c
                JOIN kb_documents d ON d.id = c.doc_id
                """
            ).fetchall()

        if not rows:
            return []

        corpus = [row["content"] for row in rows]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
        matrix = vectorizer.fit_transform(corpus + [q])
        tfidf_scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

        # 补充精确关键词匹配权重，提升中英文专有名词命中率
        q_lower = q.lower()
        terms = [t for t in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]{2,}", q_lower) if t]
        keyword_scores = np.zeros(len(rows), dtype=float)
        for idx, text in enumerate(corpus):
            lower_text = text.lower()
            bonus = 0.0
            if q_lower in lower_text:
                bonus += 0.35
            if terms:
                hits = sum(1 for term in terms if term in lower_text)
                bonus += 0.25 * (hits / len(terms))
            keyword_scores[idx] = bonus

        combined = tfidf_scores + keyword_scores
        ranked_indices = np.argsort(combined)[::-1][:top_k]

        results: list[SearchResult] = []
        for idx in ranked_indices:
            score = float(combined[idx])
            if score < min_score:
                continue
            row = rows[int(idx)]
            results.append(
                SearchResult(
                    doc_id=row["doc_id"],
                    filename=row["filename"],
                    chunk_index=row["chunk_index"],
                    content=row["content"],
                    score=round(score, 4),
                )
            )
        return results
