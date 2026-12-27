"""Document store with hybrid search, all in one SQLite file.

- Semantic search: each chunk's embedding is stored as a BLOB; at query time we
  compare the question's embedding to every chunk (cosine similarity, NumPy).
- Keyword search: SQLite's built-in FTS5 full-text index ranks chunks with BM25,
  which catches exact terms (names, codes, numbers) that embeddings can miss.
- The two rankings are merged with Reciprocal Rank Fusion (RRF).

Brute-force vector search is fast for thousands of chunks; for millions you
would swap in a vector database (pgvector, Qdrant, ...) behind the same search().

Documents belong to a visitor (owner). Documents with no owner are shared samples:
everyone can read them, and nobody can delete them through the API. Every read
takes the visitor, so one visitor's uploads never reach another.
"""

import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from app.embeddings import Embedder
from app.ingest import Chunk
from app.trace import Emit, elapsed_ms, preview

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    pages       INTEGER,
    chunks      INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    owner       TEXT  -- NULL means a shared sample document
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INTEGER,
    position    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
"""

RRF_K = 60  # standard RRF constant: dampens the advantage of the very top ranks
CANDIDATES = 20  # how many results each method contributes before fusion
TRACE_TOP = 5  # how many of each method's candidates the trace shows
MIN_VECTOR_SCORE = 0.2  # below this, a chunk is only kept if it also matched keywords
LEGACY_OWNER = "legacy"  # documents from before ownership; visitor ids are never this short

STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in is it its
me my of on or our should so that the their there this to was we what when where which who
why will with you your""".split())


@dataclass
class SearchHit:
    chunk_id: int
    document_id: int
    document: str
    page: int | None
    text: str
    score: float  # fused RRF score, used for ordering
    vector_score: float  # cosine similarity, -1..1


class DocumentStore:
    def __init__(self, db_path: Path, embedder: Embedder):
        self.db_path = db_path
        self.embedder = embedder
        self._lock = threading.Lock()
        self._matrix_cache: tuple[np.ndarray, np.ndarray, list[str | None]] | None = None  # (chunk ids, vectors, owners)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # Databases created before documents had owners: their rows may be anyone's uploads,
            # so never expose them as shared samples. They expire, and samples are seeded again.
            if "owner" not in {r["name"] for r in conn.execute("PRAGMA table_info(documents)")}:
                conn.execute("ALTER TABLE documents ADD COLUMN owner TEXT")
                conn.execute("UPDATE documents SET owner = ?", (LEGACY_OWNER,))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # --- Writing -----------------------------------------------------------

    def add_document(self, name: str, chunks: list[Chunk], pages: int | None = None,
                     owner: str | None = None, emit: Emit | None = None) -> dict:
        start = time.perf_counter()
        vectors = self.embedder.embed([c.text for c in chunks])
        if emit:
            emit({"step": "embed", "model": getattr(self.embedder, "model_name", type(self.embedder).__name__),
                  "count": len(chunks), "dims": int(vectors.shape[1]) if len(chunks) else 0, "ms": elapsed_ms(start),
                  "sample": [round(float(v), 3) for v in vectors[0][:8]] if len(chunks) else []})
        start = time.perf_counter()
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            doc_id = conn.execute(
                "INSERT INTO documents (name, pages, chunks, created_at, owner) VALUES (?, ?, ?, ?, ?)",
                (name, pages, len(chunks), created, owner)).lastrowid
            for position, (chunk, vector) in enumerate(zip(chunks, vectors)):
                chunk_id = conn.execute(
                    "INSERT INTO chunks (document_id, page, position, text, embedding) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, chunk.page, position, chunk.text, vector.astype(np.float32).tobytes())).lastrowid
                conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (chunk_id, chunk.text))
            self._matrix_cache = None
        if emit:
            emit({"step": "save", "count": len(chunks), "ms": elapsed_ms(start)})
        return {"id": doc_id, "name": name, "pages": pages, "chunks": len(chunks), "created_at": created,
                "sample": owner is None}

    def delete_document(self, document_id: int, owner: str | None = None) -> bool:
        """Delete a document only if it belongs to this owner (None means a shared sample)."""
        with self._lock, self._connect() as conn:
            if not conn.execute("SELECT 1 FROM documents WHERE id = ? AND owner IS ?", (document_id, owner)).fetchone():
                return False
            self._delete(conn, [document_id])
        return True

    def delete_expired(self, max_age_minutes: float) -> int:
        """Delete uploads older than this. Shared samples are kept."""
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
        with self._lock, self._connect() as conn:
            ids = [r["id"] for r in conn.execute(
                "SELECT id FROM documents WHERE owner IS NOT NULL AND created_at < ?",
                (cutoff.isoformat(timespec="seconds"),))]
            self._delete(conn, ids)
        return len(ids)

    def _delete(self, conn: sqlite3.Connection, document_ids: list[int]) -> None:
        for document_id in document_ids:
            conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE document_id = ?)",
                         (document_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        if document_ids:
            self._matrix_cache = None

    # --- Reading -----------------------------------------------------------

    def list_documents(self, visitor: str | None = None) -> list[dict]:
        """The shared samples plus this visitor's own uploads."""
        with self._connect() as conn:
            return [{**dict(r), "sample": bool(r["sample"])} for r in conn.execute(
                "SELECT id, name, pages, chunks, created_at, owner IS NULL AS sample FROM documents "
                "WHERE owner IS NULL OR owner = ? ORDER BY id", (visitor,))]

    def count_uploads(self, visitor: str) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM documents WHERE owner = ?", (visitor,)).fetchone()[0]

    def get_chunks(self, chunk_ids: list[int]) -> dict[int, SearchHit]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" * len(chunk_ids))
        with self._connect() as conn:
            rows = conn.execute(f"""
                SELECT c.id, c.document_id, d.name, c.page, c.text
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})""", chunk_ids)
            return {r["id"]: SearchHit(r["id"], r["document_id"], r["name"], r["page"], r["text"], 0.0, 0.0)
                    for r in rows}

    def search(self, query: str, top_k: int = 5, visitor: str | None = None,
               emit: Emit | None = None) -> list[SearchHit]:
        start = time.perf_counter()
        vector_ranked = self._vector_search(query, visitor)
        keyword_ranked = self._keyword_search(query, visitor)
        vector_scores = dict(vector_ranked)

        # Reciprocal Rank Fusion: a chunk ranked high by either method scores high.
        fused: dict[int, float] = {}
        for ranking in (vector_ranked, keyword_ranked):
            for rank, (chunk_id, _) in enumerate(ranking):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        keyword_ids = {cid for cid, _ in keyword_ranked}
        relevant = [cid for cid in fused
                    if cid in keyword_ids or vector_scores.get(cid, -1.0) >= MIN_VECTOR_SCORE]
        best = sorted(relevant, key=lambda cid: fused[cid], reverse=True)[:top_k]

        chunks = self.get_chunks(best)
        hits = []
        for cid in best:
            hit = chunks[cid]
            hit.score = round(fused[cid], 5)
            hit.vector_score = round(vector_scores.get(cid, self._similarity(query, cid)), 3)
            hits.append(hit)
        if emit:
            emit(self._describe_search(query, vector_ranked, keyword_ranked, hits, elapsed_ms(start)))
        return hits

    def _describe_search(self, query: str, vector_ranked: list[tuple[int, float]],
                         keyword_ranked: list[tuple[int, float]], hits: list[SearchHit], ms: float) -> dict:
        """What each search method found and how the two were merged."""
        shown = [cid for cid, _ in vector_ranked[:TRACE_TOP] + keyword_ranked[:TRACE_TOP]]
        chunks = self.get_chunks(list(dict.fromkeys(shown)))

        def where(hit: SearchHit) -> dict:
            return {"source_id": f"S{hit.chunk_id}", "document": hit.document, "page": hit.page}

        def top(ranking: list[tuple[int, float]]) -> list[dict]:
            return [{**where(chunks[cid]), "score": round(score, 3)} for cid, score in ranking[:TRACE_TOP]]

        vector_rank = {cid: rank for rank, (cid, _) in enumerate(vector_ranked, start=1)}
        keyword_rank = {cid: rank for rank, (cid, _) in enumerate(keyword_ranked, start=1)}
        return {
            "step": "search", "query": query, "ms": ms,
            "meaning": top(vector_ranked), "keyword": top(keyword_ranked),
            "results": [{**where(h), "fused": h.score, "similarity": h.vector_score,
                         "meaning_rank": vector_rank.get(h.chunk_id), "keyword_rank": keyword_rank.get(h.chunk_id),
                         "preview": preview(h.text)} for h in hits],
        }

    def _load_matrix(self) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
        """All chunk vectors as one matrix with their owners, cached until documents change."""
        with self._lock:
            if self._matrix_cache is None:
                with self._connect() as conn:
                    rows = conn.execute("SELECT c.id, c.embedding, d.owner FROM chunks c "
                                        "JOIN documents d ON d.id = c.document_id ORDER BY c.id").fetchall()
                ids = np.array([r["id"] for r in rows], dtype=np.int64)
                matrix = (np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                          if rows else np.zeros((0, 0), dtype=np.float32))
                self._matrix_cache = (ids, matrix, [r["owner"] for r in rows])
            return self._matrix_cache

    def _vector_search(self, query: str, visitor: str | None) -> list[tuple[int, float]]:
        ids, matrix, owners = self._load_matrix()
        allowed = np.array([o is None or o == visitor for o in owners], dtype=bool)
        if not allowed.any():
            return []
        ids, matrix = ids[allowed], matrix[allowed]
        scores = matrix @ self.embedder.embed([query])[0]  # cosine similarity (vectors are normalised)
        top = np.argsort(-scores)[:CANDIDATES]
        return [(int(ids[i]), float(scores[i])) for i in top]

    def _keyword_search(self, query: str, visitor: str | None) -> list[tuple[int, float]]:
        terms = [t for t in re.findall(r"\w+", query.lower()) if t not in STOPWORDS]
        if not terms:
            return []
        # Quote each term so user input can't use FTS5 query syntax; OR them together.
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunks_fts.rowid, bm25(chunks_fts) AS rank FROM chunks_fts "
                "JOIN chunks c ON c.id = chunks_fts.rowid JOIN documents d ON d.id = c.document_id "
                "WHERE chunks_fts MATCH ? AND (d.owner IS NULL OR d.owner = ?) "
                "ORDER BY rank LIMIT ?", (fts_query, visitor, CANDIDATES)).fetchall()
        return [(r["rowid"], -r["rank"]) for r in rows]  # bm25() is lower-is-better

    def _similarity(self, query: str, chunk_id: int) -> float:
        ids, matrix, _ = self._load_matrix()
        index = int(np.searchsorted(ids, chunk_id))
        return float(matrix[index] @ self.embedder.embed([query])[0])
