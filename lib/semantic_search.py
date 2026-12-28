"""Local FastEmbed chunk embeddings stored and searched in pgvector."""

import os
from functools import cached_property
from math import ceil

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from lib.chunking import Chunk, Chunker, chunk_hit, collapse_hits, validate_chunks
from lib.timing import log_duration
from lib.phases import SearchPhases, check_deadline, remaining_seconds, with_search_deadline
from lib.search_utils import DIMENSIONS, MODEL_NAME, ChunkConfig, DEFAULT_SEARCH_LIMIT, SearchTimeoutConfig, validate_document, validate_search

class LocalEmbeddings:
    model_name = MODEL_NAME

    @cached_property
    def model(self):
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=self.model_name)

    def document(self, text: str):
        return next(iter(self.model.passage_embed([text])))

    def query(self, text: str):
        return next(iter(self.model.query_embed([text])))


def checked_vector(vector):
    vector = np.asarray(vector, dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all() or not np.any(vector):
        raise RuntimeError(f"embedding must be a finite, nonzero {DIMENSIONS}-dimensional vector")
    return vector


class SemanticSearch:
    def __init__(self, database_url: str | None = None, *, embedder=None,
                 chunker: Chunker | None = None, timeouts: SearchTimeoutConfig | None = None) -> None:
        self.timeouts = timeouts or SearchTimeoutConfig()
        self.embedder = embedder if embedder is not None else LocalEmbeddings()
        self.chunker = chunker or Chunker(ChunkConfig(strategy="fixed"))
        self.connection = psycopg.connect(database_url or os.environ["DATABASE_URL"], autocommit=True)
        try:
            self.connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(self.connection)
            with self.connection.transaction():
                self.connection.execute(f"""
                    CREATE TABLE IF NOT EXISTS search_documents (
                        id text PRIMARY KEY,
                        document_id text NOT NULL,
                        document jsonb NOT NULL,
                        chunk jsonb NOT NULL,
                        embedding vector({DIMENSIONS}) NOT NULL,
                        model text NOT NULL
                    )
                """)
                # Upgrade legacy whole-message rows without dropping their vectors.
                self.connection.execute("ALTER TABLE search_documents ADD COLUMN IF NOT EXISTS document_id text")
                self.connection.execute("ALTER TABLE search_documents ADD COLUMN IF NOT EXISTS chunk jsonb")
                self.connection.execute("""
                    UPDATE search_documents SET document_id = id, chunk = jsonb_build_object(
                        'index', 0, 'start', 0, 'end', length(document->>'content'),
                        'text', document->>'content'
                    ) WHERE document_id IS NULL
                """)
                self.connection.execute("ALTER TABLE search_documents ALTER COLUMN document_id SET NOT NULL")
                self.connection.execute("ALTER TABLE search_documents ALTER COLUMN chunk SET NOT NULL")
                self.connection.execute("""
                    CREATE INDEX IF NOT EXISTS search_documents_document_id ON search_documents (document_id)
                """)
                self.connection.execute("""
                    CREATE INDEX IF NOT EXISTS search_documents_embedding_hnsw
                    ON search_documents USING hnsw (embedding vector_cosine_ops)
                """)
        except Exception:
            self.close()
            raise

    def add_document(self, document: dict, *, chunks: list[Chunk] | None = None) -> None:
        validate_document(document)
        chunks = self.chunker.split(document["content"], embed=self.embedder.document) if chunks is None else chunks
        validate_chunks(document["content"], chunks)
        # Compute before opening the transaction: embedding failures preserve old rows.
        vectors = [checked_vector(self.embedder.document(chunk.text)) for chunk in chunks]
        with self.connection.transaction():
            self.connection.execute("DELETE FROM search_documents WHERE document_id = %s", (document["id"],))
            with self.connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO search_documents (id, document_id, document, chunk, embedding, model)
                    VALUES (%s, %s, %s, %s, %s, %s)
                """, [
                    (f"{document['id']}:chunk:{chunk.index}", document["id"], Jsonb(document),
                     Jsonb(chunk.to_dict()), vector, self.embedder.model_name)
                    for chunk, vector in zip(chunks, vectors)
                ])

    def remove_document(self, document_id: str) -> bool:
        return self.connection.execute(
            "DELETE FROM search_documents WHERE document_id = %s", (document_id,)
        ).rowcount > 0

    @log_duration("query_embedding")
    def embed_query(self, query: str):
        check_deadline()
        vector = checked_vector(self.embedder.query(query))
        check_deadline()
        return vector

    def _retrieval_execute(self, query, parameters=()):
        remaining = remaining_seconds()
        if remaining is not None:
            self.connection.execute(
                "SELECT set_config('statement_timeout', %s, true)",
                (str(max(1, ceil(remaining * 1000))),),
            )
        try:
            result = self.connection.execute(query, parameters)
        except psycopg.errors.QueryCanceled:
            check_deadline()
            raise
        check_deadline()
        return result

    @log_duration("semantic_search")
    @with_search_deadline
    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT, *, include_chunks=False) -> list[dict]:
        validate_search(query, limit)
        if not query.strip() or limit == 0:
            return []
        phases = SearchPhases(self.timeouts)
        with phases.phase("embedding"):
            vector = self.embed_query(query)
        with phases.phase("retrieval"):
            return self.search_by_vector(vector, limit, include_chunks=include_chunks)

    @log_duration("vector_retrieval")
    def search_by_vector(self, vector, limit: int = DEFAULT_SEARCH_LIMIT, *, include_chunks=False) -> list[dict]:
        validate_search("", limit)
        if limit == 0:
            return []
        vector = checked_vector(vector)
        requested = max(limit * 4, 16)
        exact = False
        with self.connection.transaction():
            while True:
                self._retrieval_execute(
                    "SELECT set_config('hnsw.ef_search', %s, true)", (str(min(max(requested, 40), 1000)),)
                )
                order = "(embedding <=> %s) + 0" if exact else "embedding <=> %s"
                rows = self._retrieval_execute(f"""
                    SELECT document, chunk, 1 - (embedding <=> %s) AS score
                    FROM search_documents WHERE model = %s
                    ORDER BY {order} LIMIT %s
                """, (vector, self.embedder.model_name, vector, requested)).fetchall()
                hits = [chunk_hit(document, chunk, score) for document, chunk, score in rows]
                results = collapse_hits(hits, limit, include_chunks=include_chunks)
                if len(results) >= limit:
                    return results
                if len(rows) < requested:
                    if exact:
                        return results
                    available = self._retrieval_execute(
                        "SELECT count(DISTINCT document_id) FROM search_documents WHERE model = %s",
                        (self.embedder.model_name,),
                    ).fetchone()[0]
                    if len(results) >= available:
                        return results
                    # HNSW can run out of candidates after model filtering or
                    # message deduplication. An exact fallback fills the limit.
                    exact = True
                else:
                    requested *= 2

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
