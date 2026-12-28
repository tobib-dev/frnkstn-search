"""Persistent Tantivy BM25 retrieval over replaceable message chunks."""

import json
from pathlib import Path

import tantivy

from lib.chunking import Chunk, Chunker, chunk_hit, collapse_hits, validate_chunks
from lib.timing import log_duration
from lib.phases import check_deadline
from lib.search_utils import ChunkConfig, DEFAULT_SEARCH_LIMIT, tokenize, validate_document, validate_search


class InvertedIndex:
    def __init__(self, path: str | Path | None = None, *, read_only: bool = False,
                 chunker: Chunker | None = None) -> None:
        builder = tantivy.SchemaBuilder()
        builder.add_text_field("id", stored=True, tokenizer_name="raw")
        builder.add_text_field("content", tokenizer_name="whitespace")
        builder.add_bytes_field("document", stored=True)
        schema = builder.build()
        self.chunker = chunker or Chunker(ChunkConfig(strategy="fixed"))
        if read_only:
            if path is None:
                raise ValueError("a path is required for a read-only index")
            self.index = tantivy.Index.open(str(path))
            self.writer = None
        else:
            if path is not None:
                Path(path).mkdir(parents=True, exist_ok=True)
            self.index = tantivy.Index(schema, path=str(path) if path is not None else None)
            self.writer = self.index.writer(heap_size=15_000_000, num_threads=1)

    def add_document(self, document: dict, *, chunks: list[Chunk] | None = None) -> None:
        """Replace all chunks in one commit, including when a message shrinks."""
        if self.writer is None:
            raise RuntimeError("index is read-only")
        validate_document(document)
        chunks = self.chunker.split(document["content"]) if chunks is None else chunks
        validate_chunks(document["content"], chunks)
        indexed = []
        for chunk in chunks:
            payload = json.dumps({"_search_format": 1, "document": document,
                                  "chunk": chunk.to_dict()}, allow_nan=False)
            entry = tantivy.Document(id=document["id"], content=" ".join(tokenize(chunk.text)))
            entry.add_bytes("document", payload.encode("utf-8"))
            indexed.append(entry)
        try:
            self.writer.delete_documents_by_term("id", document["id"])
            for entry in indexed:
                self.writer.add_document(entry)
            self.writer.commit()
        except Exception:
            self.writer.rollback()
            raise
        self.index.reload()

    def remove_document(self, document_id: str) -> bool:
        if self.writer is None:
            raise RuntimeError("index is read-only")
        query = tantivy.Query.term_query(self.index.schema, "id", document_id)
        exists = self.index.searcher().search(query, 1).count > 0
        self.writer.delete_documents_by_term("id", document_id)
        self.writer.commit()
        self.index.reload()
        return exists

    def vocabulary(self, limit: int = 10_000) -> dict[str, int]:
        """Use the persisted term dictionary; no separate spelling file to rebuild."""
        self.index.reload()
        return dict(self.index.searcher().terms_with_prefix("content", "", limit=limit))

    @log_duration("keyword_search")
    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT, *, include_chunks=False) -> list[dict]:
        """Rank messages by their best chunk; literal OR terms, no query parser syntax."""
        validate_search(query, limit)
        terms = sorted(set(tokenize(query)))
        if not terms or limit == 0:
            return []
        parsed = tantivy.Query.boolean_query([
            (tantivy.Occur.Should, tantivy.Query.term_query(self.index.schema, "content", term))
            for term in terms
        ])
        self.index.reload()
        searcher = self.index.searcher()
        requested = max(limit * 4, 16)
        while True:
            check_deadline()
            matches = searcher.search(parsed, requested)
            check_deadline()
            hits = []
            for score, address in matches.hits:
                payload = json.loads(searcher.doc(address).get_first("document"))
                if payload.get("_search_format") == 1 and "document" in payload and "chunk" in payload:
                    document, chunk = payload["document"], payload["chunk"]
                else:
                    # The old on-disk schema remains readable until messages replay.
                    document = payload
                    chunk = Chunk(0, 0, len(document["content"]), document["content"]).to_dict()
                hits.append(chunk_hit(document, chunk, score))
            results = collapse_hits(hits, limit, include_chunks=include_chunks)
            if len(results) >= limit or len(matches.hits) >= matches.count:
                return results
            requested *= 2

    def close(self) -> None:
        if self.writer is not None:
            self.writer.wait_merging_threads()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
