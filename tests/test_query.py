import tempfile
import unittest

from lib.inverted_index import InvertedIndex
from lib.query import QueryProcessor, one_edit_apart


class QueryTests(unittest.TestCase):
    def test_spelling_edits_and_ambiguity(self):
        processor = QueryProcessor({})
        vocabulary = {'message': 10, 'rabbitmq': 4, 'stream': 3, 'plane': 1, 'plans': 1}
        for typo, expected in [('mesage', 'message'), ('messsage', 'message'),
                               ('mesxage', 'message'), ('messgae', 'message')]:
            with self.subTest(typo=typo):
                plan = processor.prepare(typo, vocabulary)
                self.assertEqual(plan.corrected, expected)
                self.assertIn(typo, plan.keyword)
                self.assertIn(expected, plan.keyword)
        self.assertEqual(processor.prepare('plant', vocabulary).corrected, 'plant')
        self.assertFalse(one_edit_apart('stream', 'database'))
        self.assertFalse(one_edit_apart('stream', 'stream'))

    def test_known_terms_ids_code_quotes_and_urls_are_preserved(self):
        processor = QueryProcessor({})
        query = '"mesage" `mesage` mesage_id https://mesage.example/a user@mesage.dev ABC123 mesage.'
        plan = processor.prepare(query, {'message': 10, 'abc': 10})
        self.assertEqual(plan.corrected, query[:-7] + 'message.')
        self.assertEqual(processor.prepare('mesage', {'mesage': 1, 'message': 100}).corrected, 'mesage')

    def test_rewrites_are_bounded_configurable_and_optional(self):
        processor = QueryProcessor({'dm': 'direct message', 'bm25': 'keyword ranking'})
        plan = processor.prepare('DM bm25', {})
        self.assertEqual(plan.expansions, ['direct message', 'keyword ranking'])
        self.assertIn('direct message', plan.semantic)
        self.assertIn('dm', plan.keyword)
        self.assertEqual(processor.prepare('"dm" `bm25`', {}).expansions, [])
        disabled = processor.prepare('mesage dm', {'message': 5}, correct=False, rewrite=False)
        self.assertEqual(disabled.corrected, 'mesage dm')
        self.assertEqual(disabled.corrections, {})
        self.assertEqual(disabled.expansions, [])
        self.assertEqual(processor.prepare('', {}).keyword, '')

    def test_spelling_vocabulary_survives_index_reopen(self):
        with tempfile.TemporaryDirectory() as directory:
            with InvertedIndex(directory) as index:
                index.add_document({'id': '1', 'content': 'rabbitmq stream message'})
            with InvertedIndex(directory, read_only=True) as index:
                plan = QueryProcessor({}).prepare('rabbitqm', index.vocabulary())
                self.assertEqual(plan.corrected, 'rabbitmq')
                self.assertEqual(index.search(plan.keyword)[0]['id'], '1')
