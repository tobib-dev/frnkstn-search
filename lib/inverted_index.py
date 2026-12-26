"""Tantivy BM25 keyword index, optionally persisted on disk."""

import json
from pathlib import Path

import tantivy

from lib.search_utils import DEFAULT_SEARCH_LIMIT, tokenize, validate_document, validate_search


class InvertedIndex:
    def __init__(self, path: str | Path | None = None, *, read_only: bool = False) -> None:
        builder = tantivy.SchemaBuilder()
        builder.add_text_field("id", stored=True, tokenizer_name="raw")
        builder.add_text_field("content", tokenizer_name="whitespace")
        builder.add_bytes_field("document", stored=True)
        schema = builder.build()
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

    def add_document(self, document: dict) -> None:
        """Commit an insert or replacement before returning."""
        if self.writer is None:
            raise RuntimeError("index is read-only")
        validate_document(document)
        payload = json.dumps(document, allow_nan=False)
        indexed = tantivy.Document(
            id=document["id"], content=" ".join(tokenize(document["content"]))
        )
        indexed.add_bytes("document", payload.encode("utf-8"))
        self.writer.delete_documents_by_term("id", document["id"])
        self.writer.add_document(indexed)
        self.writer.commit()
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

    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
        """Search literal normalized terms with OR semantics and BM25 ranking."""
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
        return [
            dict(json.loads(searcher.doc(address).get_first("document")), score=score)
            for score, address in searcher.search(parsed, limit).hits
        ]

    def close(self) -> None:
        if self.writer is not None:
            self.writer.wait_merging_threads()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
