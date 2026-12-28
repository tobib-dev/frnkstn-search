import unittest
from unittest.mock import Mock

from lib.fusion import reciprocal_rank_fusion
from lib.query import QueryPlan, QueryProcessor
from lib.search import SearchIndex
from lib.search_utils import (
    EnhancementMethod,
    SearchMethod,
    SearchOptions,
)


def hit(document_id, score=1):
    return {'id': document_id, 'content': document_id, 'score': score}


class HybridTests(unittest.TestCase):
    def test_rrf_formula_duplicates_and_deterministic_ties(self):
        rankings = {'keyword': [hit('a', 900), hit('b'), hit('b'), hit('c')],
                    'semantic': [hit('b', 0.1), hit('a', 0.01), hit('d')]}
        result = reciprocal_rank_fusion(rankings, k=60)
        self.assertEqual([item['id'] for item in result], ['a', 'b', 'c', 'd'])
        self.assertAlmostEqual(result[0]['score'], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(result[2]['score'], 1 / 63)
        self.assertEqual(result[1]['retrieval']['keyword']['rank'], 2)
        self.assertEqual(rankings['keyword'][0]['score'], 900)

    def test_weights_limits_and_missing_backend_hits(self):
        result = reciprocal_rank_fusion({'keyword': [hit('a')], 'semantic': [hit('b')]},
                                        weights={'keyword': 0, 'semantic': 2}, limit=1)
        self.assertEqual(result[0]['id'], 'b')
        self.assertAlmostEqual(result[0]['score'], 2 / 61)
        self.assertEqual(reciprocal_rank_fusion({'keyword': [], 'semantic': [hit('b')]})[0]['id'], 'b')
        for kwargs in ({'k': 0}, {'k': float('nan')}, {'limit': -1},
                       {'weights': {'keyword': 0, 'semantic': 0}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reciprocal_rank_fusion({'keyword': [], 'semantic': []}, **kwargs)

    def test_pipeline_uses_corrected_rewritten_queries_and_exposes_plan(self):
        keyword, semantic = Mock(), Mock()
        keyword.search.return_value = [hit('keyword-only'), hit('both')]
        semantic.embed_query.return_value = 'query-vector'
        semantic.search_by_vector.return_value = [hit('both'), hit('semantic-only')]
        processor = Mock(spec=QueryProcessor)
        processor.prepare.return_value = QueryPlan(
            'mesage dm', 'message dm', 'mesage dm message direct', 'message dm direct message',
            {'mesage': 'message'}, ['direct message'],
        )
        index = SearchIndex(keyword, semantic, processor=processor)
        response = index.search('mesage dm', SearchOptions(limit=2, candidate_limit=7, explain=True))
        self.assertEqual(response['query']['corrections'], {'mesage': 'message'})
        self.assertEqual(response['results'][0]['id'], 'both')
        self.assertGreaterEqual(response['duration_ms'], 0)
        processor.prepare.assert_called_once_with('mesage dm', method=EnhancementMethod.OPENROUTER)
        keyword.search.assert_called_once_with('mesage dm message direct', 7, include_chunks=True)
        semantic.embed_query.assert_called_once_with('message dm direct message')
        semantic.search_by_vector.assert_called_once_with('query-vector', 7, include_chunks=True)
        keyword.search.reset_mock()
        semantic.search_by_vector.reset_mock()
        semantic.embed_query.reset_mock()
        self.assertEqual(index.search('', SearchOptions(explain=True))['results'], [])
        self.assertEqual(index.search('anything', SearchOptions(limit=0)), [])
        keyword.search.assert_not_called()
        semantic.search_by_vector.assert_not_called()
        semantic.embed_query.assert_not_called()
        processor.prepare.assert_called_with('anything', method=None)

    def test_keyword_only_pipeline_needs_no_model_or_postgres(self):
        keyword = Mock()
        keyword.search.return_value = [hit('a')]
        processor = Mock(spec=QueryProcessor)
        processor.prepare.return_value = QueryPlan('hello', 'hello', 'hello', 'hello', {}, [])
        index = SearchIndex(keyword, None, processor=processor)
        self.assertEqual(index.search('hello', SearchOptions(method=SearchMethod.KEYWORD))[0]['id'], 'a')
        with self.assertRaises(RuntimeError):
            index.search('hello', SearchOptions(method=SearchMethod.HYBRID))
