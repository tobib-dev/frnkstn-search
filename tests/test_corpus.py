import json
import os
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from lib.search_utils import DIMENSIONS
from lib.corpus import client_fetch, normalize_message, read_corpus
from lib.inverted_index import InvertedIndex
from lib.search import SearchIndex
from lib.semantic_search import SemanticSearch

CORPUS_PATH = Path(__file__).resolve().parents[1] / "data/corpus/messages.jsonl"


class CorpusEmbeddings:
    def document(self, text):
        return [1.0] + [0.0] * (DIMENSIONS - 1)

    query = document


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.documents = read_corpus(CORPUS_PATH)

    def test_corpus_has_both_message_types_and_complete_client_lookups(self):
        self.assertEqual(len(self.documents), 24)
        self.assertEqual({doc["message_type"] for doc in self.documents},
                         {"direct_message", "channel_message"})
        for document in self.documents:
            with self.subTest(document_id=document["id"]):
                self.assertTrue(document["synthetic"])
                self.assertEqual(normalize_message(document), document)
                lookup = client_fetch(document)
                if document["message_type"] == "direct_message":
                    self.assertEqual(lookup["method"], "dms.v1.DMService/GetMessage")
                    self.assertEqual(lookup["request"], {"item": {
                        "dm_id": document["dm_id"], "message_id": document["message_id"],
                    }})
                else:
                    self.assertEqual(lookup["method"], "servers.v1.ServerService/GetMessage")
                    self.assertEqual(lookup["request"], {
                        field: document[field] for field in ("server_id", "channel_id", "message_id")
                    })

    def test_keyword_roundtrip_preserves_all_metadata_and_client_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            with InvertedIndex(directory) as index:
                for document in self.documents:
                    index.add_document(document)
            with InvertedIndex(directory, read_only=True) as index:
                matches = {doc["id"]: doc for doc in index.search(
                    " ".join(doc["content"] for doc in self.documents), limit=100
                )}
                self.assertEqual(len(matches), len(self.documents))
                for document in self.documents:
                    result = matches[document["id"]].copy()
                    self.assertGreater(result.pop("score"), 0)
                    self.assertEqual(result, document)
                    self.assertEqual(client_fetch(result), client_fetch(document))

    def test_missing_invalid_and_ambiguous_routing_is_rejected(self):
        for document in (self.documents[0], self.documents[-1]):
            for field in ("message_type", "message_id", "author_id") + (
                ("dm_id", "receiver_id") if document["message_type"] == "direct_message"
                else ("server_id", "channel_id")
            ):
                invalid = document.copy()
                del invalid[field]
                with self.subTest(field=field), self.assertRaises(ValueError):
                    normalize_message(invalid)
        for changes in ({"message_id": "not-a-uuid"}, {"server_id": str(uuid4())},
                        {"id": "wrong"}, {"content": None}, {"extra": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize_message(dict(self.documents[0], **changes))

    def test_scoped_ids_prevent_collisions(self):
        dm = self.documents[0].copy()
        dm.pop("id")
        channel = self.documents[-1].copy()
        channel.pop("id")
        channel["message_id"] = dm["message_id"]
        another_dm = dict(dm, dm_id=str(uuid4()))
        self.assertEqual(len({normalize_message(doc)["id"] for doc in (dm, channel, another_dm)}), 3)

    def test_jsonl_errors_include_line_number_and_reject_duplicates(self):
        document = json.dumps(self.documents[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            for second_line in ("not json", document, '{"content": "missing routing"}'):
                path.write_text(document + "\n" + second_line + "\n")
                with self.subTest(line=second_line), self.assertRaisesRegex(ValueError, r":2:"):
                    read_corpus(path)


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "requires TEST_DATABASE_URL")
class CorpusIntegrationTests(unittest.TestCase):
    def test_both_backends_return_identical_lookup_metadata_after_replay(self):
        embedder = CorpusEmbeddings()
        embedder.model_name = "corpus-test-" + str(uuid4())
        with tempfile.TemporaryDirectory() as directory, InvertedIndex(directory) as keyword, \
                SemanticSearch(os.environ["TEST_DATABASE_URL"], embedder=embedder) as semantic:
            index = SearchIndex(keyword, semantic)
            documents = read_corpus(CORPUS_PATH)
            documents = [documents[0], documents[-1]]
            for document in documents:
                document.pop("id")
                document["message_id"] = str(uuid4())
            documents = [normalize_message(document) for document in documents]
            try:
                for document in documents:
                    index.add_document(document)
                    index.add_document(document)
                semantic_results = semantic.search("messages", 10)
                keyword_results = keyword.search(" ".join(doc["content"] for doc in documents), 10)
                for results in (semantic_results, keyword_results):
                    self.assertEqual(len(results), 2)
                    by_id = {doc["id"]: doc for doc in results}
                    for document in documents:
                        result = by_id[document["id"]].copy()
                        result.pop("score")
                        self.assertEqual(result, document)
                        self.assertEqual(client_fetch(result), client_fetch(document))
            finally:
                for document in documents:
                    index.remove_document(document["id"])


if __name__ == "__main__":
    unittest.main()
