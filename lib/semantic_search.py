"""Local FastEmbed embeddings stored and searched in pgvector."""

import os
from functools import cached_property

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from lib.search_utils import DEFAULT_SEARCH_LIMIT, validate_document, validate_search

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384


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
    def __init__(self, database_url: str | None = None, *, embedder=None) -> None:
        self.embedder = embedder if embedder is not None else LocalEmbeddings()
        self.connection = psycopg.connect(
            database_url or os.environ["DATABASE_URL"], autocommit=True
        )
        try:
            self.connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(self.connection)
            self.connection.execute(f"""
                CREATE TABLE IF NOT EXISTS search_documents (
                    id text PRIMARY KEY,
                    document jsonb NOT NULL,
                    embedding vector({DIMENSIONS}) NOT NULL,
                    model text NOT NULL
                )
            """)
            self.connection.execute("""
                CREATE INDEX IF NOT EXISTS search_documents_embedding_hnsw
                ON search_documents USING hnsw (embedding vector_cosine_ops)
            """)
        except Exception:
            self.close()
            raise

    def add_document(self, document: dict) -> None:
        validate_document(document)
        vector = checked_vector(self.embedder.document(document["content"]))
        self.connection.execute("""
            INSERT INTO search_documents (id, document, embedding, model)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                document = EXCLUDED.document, embedding = EXCLUDED.embedding, model = EXCLUDED.model
        """, (document["id"], Jsonb(document), vector, self.embedder.model_name))

    def remove_document(self, document_id: str) -> bool:
        return self.connection.execute(
            "DELETE FROM search_documents WHERE id = %s", (document_id,)
        ).rowcount > 0

    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        validate_search(query, limit)
        if not query.strip() or limit == 0:
            return []
        vector = checked_vector(self.embedder.query(query))
        rows = self.connection.execute("""
            SELECT document, 1 - (embedding <=> %s) AS score
            FROM search_documents WHERE model = %s
            ORDER BY embedding <=> %s LIMIT %s
        """, (vector, self.embedder.model_name, vector, limit)).fetchall()
        return [dict(document, score=float(score)) for document, score in rows]

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
