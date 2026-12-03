"""Idempotent SHA-256 document ingestion pipeline for PDF, DOCX, and TXT/MD files."""

import hashlib
import mimetypes
import re
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import delete, insert, select
from sqlalchemy.engine import Engine

from app.connectors.base import BaseVectorConnector, VectorChunk
from app.core.config import Settings
from app.core.logging import get_logger
from app.sync.schema_init import document_pages_table, document_registry_table

logger = get_logger(__name__)

_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class BaseEmbedder(ABC):
    """Abstract text embedding interface."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""


class FastEmbedder(BaseEmbedder):
    """Local CPU-friendly embedder powered by fastembed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vecs = list(self._model.query_embed(text))
        return vecs[0].tolist()


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI API embedder."""

    def __init__(self, model_name: str, api_key: str | None = None) -> None:
        from langchain_openai import OpenAIEmbeddings

        kwargs: dict = {"model": model_name}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = OpenAIEmbeddings(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Instantiate configured embedding model."""
    if settings.EMBEDDING_PROVIDER == "fastembed":
        return FastEmbedder(model_name=settings.EMBEDDING_MODEL)
    if settings.EMBEDDING_PROVIDER == "openai":
        api_key = settings.LLM_API_KEY.get_secret_value() if settings.LLM_API_KEY else None
        return OpenAIEmbedder(model_name=settings.EMBEDDING_MODEL, api_key=api_key)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.EMBEDDING_PROVIDER}")


def compute_sparse_vector(text: str, vocab_size: int = 100_000) -> tuple[list[int], list[float]]:
    """Compute a lightweight deterministic BM25-style hashed term-frequency sparse vector."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return [], []
    counts = Counter(tokens)
    bucket_weights: dict[int, float] = {}
    for token, freq in counts.items():
        idx = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % vocab_size
        # Sublinear TF weighting
        weight = 1.0 + (freq - 1) * 0.5
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight
    sorted_items = sorted(bucket_weights.items())
    return [i for i, _ in sorted_items], [w for _, w in sorted_items]


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _compute_doc_id(relative_path: str) -> str:
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:32]


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Extract (1-based page_number, text) pairs from PDF, DOCX, or TXT/MD."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pymupdf

        pages: list[tuple[int, str]] = []
        with pymupdf.open(path) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = (page.get_text("text") or "").strip()
                if txt:
                    pages.append((idx, txt))
        return pages

    if ext == ".docx":
        import docx

        document = docx.Document(str(path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    paragraphs.append(row_txt)
        full_text = "\n\n".join(paragraphs)
        return [(1, full_text)] if full_text else []

    if ext in (".txt", ".md"):
        content = path.read_text(encoding="utf-8", errors="replace").strip()
        return [(1, content)] if content else []

    return []


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character chunks respecting word boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            space_idx = cleaned.rfind(" ", start + step // 2, end)
            if space_idx > start:
                end = space_idx
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


@dataclass
class DocIngestStats:
    scanned: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0


def ingest_documents(
    source_dir: str | Path,
    app_engine: Engine,
    vector_connector: BaseVectorConnector,
    embedder: BaseEmbedder,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> DocIngestStats:
    """Scan `source_dir` and idempotently ingest new/changed documents via SHA-256."""
    root = Path(source_dir)
    stats = DocIngestStats()
    if not root.exists():
        logger.warning("docs_source_dir_missing", path=str(root))
        return stats

    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
    )
    stats.scanned = len(files)

    with app_engine.connect() as conn:
        existing_rows = conn.execute(
            select(
                document_registry_table.c.doc_id,
                document_registry_table.c.file_hash_sha256,
                document_registry_table.c.status,
            )
        ).fetchall()
    existing_map = {r[0]: (r[1], r[2]) for r in existing_rows}

    seen_doc_ids: set[str] = set()

    for file_path in files:
        rel_path = file_path.relative_to(root).as_posix()
        doc_id = _compute_doc_id(rel_path)
        seen_doc_ids.add(doc_id)

        try:
            file_hash = compute_file_sha256(file_path)
            prev = existing_map.get(doc_id)
            if prev and prev[0] == file_hash and prev[1] == "indexed":
                stats.skipped += 1
                continue

            # New or modified file: remove previous vectors/pages first
            if prev is not None:
                vector_connector.delete_by_doc_id(doc_id)

            pages = extract_pages(file_path)
            chunk_records: list[tuple[int, int, str]] = []
            for page_num, page_text in pages:
                for chunk_idx, piece in enumerate(chunk_text(page_text, chunk_size, chunk_overlap)):
                    chunk_records.append((page_num, chunk_idx, piece))

            embeddings = (
                embedder.embed_documents([c[2] for c in chunk_records]) if chunk_records else []
            )

            vector_chunks: list[VectorChunk] = []
            for (page_num, chunk_idx, piece), emb in zip(chunk_records, embeddings, strict=True):
                sparse_idx, sparse_val = compute_sparse_vector(piece)
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{page_num}:{chunk_idx}"))
                vector_chunks.append(
                    VectorChunk(
                        chunk_id=point_id,
                        doc_id=doc_id,
                        doc_name=file_path.name,
                        page_number=page_num,
                        chunk_index=chunk_idx,
                        content=piece,
                        file_hash=file_hash,
                        embedding=emb,
                        sparse_indices=sparse_idx,
                        sparse_values=sparse_val,
                        metadata={"relative_path": rel_path},
                    )
                )

            if vector_chunks:
                vector_connector.upsert_chunks(vector_chunks)

            mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
            now = datetime.now(UTC)

            with app_engine.begin() as conn:
                conn.execute(
                    delete(document_pages_table).where(document_pages_table.c.doc_id == doc_id)
                )
                conn.execute(
                    delete(document_registry_table).where(
                        document_registry_table.c.doc_id == doc_id
                    )
                )
                conn.execute(
                    insert(document_registry_table).values(
                        doc_id=doc_id,
                        file_path=rel_path,
                        file_name=file_path.name,
                        file_hash_sha256=file_hash,
                        file_size_bytes=file_path.stat().st_size,
                        mime_type=mime_type,
                        total_pages=len(pages),
                        chunk_count=len(vector_chunks),
                        status="indexed",
                        last_synced_at=now,
                    )
                )
                for page_num, page_text in pages:
                    conn.execute(
                        insert(document_pages_table).values(
                            doc_id=doc_id,
                            page_number=page_num,
                            raw_text=page_text,
                        )
                    )

            stats.processed += 1
            logger.info(
                "document_indexed",
                doc_name=file_path.name,
                pages=len(pages),
                chunks=len(vector_chunks),
            )
        except Exception as exc:
            stats.failed += 1
            logger.error("document_ingest_failed", file=rel_path, error=str(exc))

    # Clean up documents deleted from disk
    removed_ids = set(existing_map.keys()) - seen_doc_ids
    for removed_id in removed_ids:
        try:
            vector_connector.delete_by_doc_id(removed_id)
            with app_engine.begin() as conn:
                conn.execute(
                    delete(document_registry_table).where(
                        document_registry_table.c.doc_id == removed_id
                    )
                )
        except Exception as exc:
            logger.warning("deleted_doc_cleanup_failed", doc_id=removed_id, error=str(exc))

    return stats
