"""Set TEST_DATABASE_URL to a disposable pgvector database for integration tests."""

import os
import unittest
from unittest.mock import Mock
from uuid import uuid4
from pathlib import Path

from lib.search_utils import DIMENSIONS
from lib.corpus import read_corpus

import numpy as np

from lib.inverted_index import InvertedIndex
from lib.search import SearchIndex
from lib.semantic_search import SemanticSearch, checked_vector


class FakeEmbeddings:
    model_name = "test-embeddings"

    def document(self, text):
        result = np.zeros(DIMENSIONS, dtype=np.float32)
        result[0 if "cat" in text else 1] = 1
        return result

    query = document


class ValidationTests(unittest.TestCase):
    def test_rejects_invalid_vectors(self):
        for vector in ([1], np.zeros(DIMENSIONS), np.full(DIMENSIONS, np.nan)):
            with self.subTest(vector=repr(vector)[:30]), self.assertRaises(RuntimeError):
                checked_vector(vector)

    def test_partial_write_failure_propagates_and_can_be_replayed(self):
        semantic = Mock()
        with InvertedIndex() as keyword:
            index = SearchIndex(keyword, semantic)
            document = read_corpus(Path(__file__).resolve().parents[1] / "data/corpus/messages.jsonl")[0]
            document["content"] = "cat"
            semantic.add_document.side_effect = RuntimeError("database unavailable")
            with self.assertRaises(RuntimeError):
                index.add_document(document)
            self.assertEqual(keyword.search("cat"), [])
            semantic.add_document.side_effect = None
            index.add_document(document)
            index.add_document(document)
            self.assertEqual(len(keyword.search("cat")), 1)


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "requires TEST_DATABASE_URL")
class SemanticIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.embedder = FakeEmbeddings()
        self.embedder.model_name = "test-" + str(uuid4())
        self.search = SemanticSearch(os.environ["TEST_DATABASE_URL"], embedder=self.embedder)
        self.addCleanup(lambda: self.search.close())
        self.ids = [str(uuid4()), str(uuid4())]
        for document_id in self.ids:
            self.addCleanup(lambda key=document_id: self.search.remove_document(key))
        self.search.add_document({"id": self.ids[0], "content": "cat", "channel_id": "pets"})
        self.search.add_document({"id": self.ids[1], "content": "truck"})

    def test_cosine_ranking_metadata_replacement_and_removal(self):
        matches = self.search.search("cat", 1)
        self.assertEqual(matches[0]["id"], self.ids[0])
        self.assertEqual(matches[0]["channel_id"], "pets")
        self.assertAlmostEqual(matches[0]["score"], 1)
        document = {"id": self.ids[0], "content": "truck", "updated": True}
        self.search.add_document(document)
        self.search.add_document(document)
        matches = self.search.search("truck")
        updated = [match for match in matches if match["id"] == self.ids[0]]
        self.assertEqual(len(updated), 1)
        self.assertTrue(updated[0]["updated"])
        self.assertAlmostEqual(updated[0]["score"], 1)
        self.assertTrue(self.search.remove_document(self.ids[0]))
        self.assertFalse(self.search.remove_document(self.ids[0]))
        self.assertNotIn(self.ids[0], [match["id"] for match in self.search.search("cat")])

    def test_reopen_empty_query_and_model_isolation(self):
        self.search.close()
        self.search = SemanticSearch(os.environ["TEST_DATABASE_URL"], embedder=self.embedder)
        self.assertEqual(self.search.search("cat", 1)[0]["id"], self.ids[0])
        self.assertEqual(self.search.search(""), [])
        self.assertEqual(self.search.search("cat", 0), [])
        with self.assertRaises(ValueError):
            self.search.search("cat", -1)
        self.search.embedder.model_name = "another-model"
        self.assertEqual(self.search.search("cat"), [])


if __name__ == "__main__":
    unittest.main()
