import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from lib.query import QueryPlan, QueryProcessor
from lib.reranking import CrossEncoderReranker
from lib.search import SearchIndex, read_batch_queries
from lib.search_utils import (
    BatchSearchOptions,
    RerankMethod,
    SearchMethod,
    SearchOptions,
)


class BatchTests(unittest.TestCase):
    def make_index(self):
        keyword = Mock()
        keyword.search.side_effect = lambda query, *args, **kwargs: [
            {'id': query + '-first', 'content': 'unrelated', 'score': 10},
            {'id': query + '-second', 'content': 'relevant', 'score': 1},
        ]
        processor = Mock(spec=QueryProcessor)
        processor.prepare.side_effect = lambda query, **kwargs: QueryPlan(query, query, query, query, {}, [])
        encoder = Mock()
        encoder.rerank_pairs.side_effect = lambda pairs, **kwargs: [int(text == 'relevant') for _, text in pairs]
        index = SearchIndex(keyword, None, processor=processor, reranker=CrossEncoderReranker(encoder=encoder))
        return index, keyword, encoder

    def test_reranking_scores_candidates_before_result_limit(self):
        index, keyword, _ = self.make_index()
        response = index.search('alpha', SearchOptions(method=SearchMethod.KEYWORD, limit=1, candidate_limit=5, rerank=RerankMethod.CROSS_ENCODER, explain=True))
        self.assertEqual(response['results'][0]['id'], 'alpha-second')
        keyword.search.assert_called_once_with('alpha', 5, include_chunks=True)

    def test_batch_order_and_cross_query_inference(self):
        index, keyword, encoder = self.make_index()
        report = index.search_batch(['alpha', 'beta', ''], BatchSearchOptions(search=SearchOptions(method=SearchMethod.KEYWORD, limit=1, rerank=RerankMethod.CROSS_ENCODER), batch_size=2))
        self.assertEqual([row['query']['original'] for row in report['results']], ['alpha', 'beta', ''])
        self.assertEqual([[hit['id'] for hit in row['results']] for row in report['results']],
                         [['alpha-second'], ['beta-second'], []])
        self.assertGreaterEqual(report['duration_ms'], 0)
        self.assertEqual(encoder.rerank_pairs.call_count, 1)
        self.assertEqual(len(encoder.rerank_pairs.call_args.args[0]), 4)
        self.assertEqual(keyword.search.call_count, 2)
        self.assertIn('retrieval_duration_ms', report['results'][0])
        self.assertIn('rerank_batch_duration_ms', report['results'][0])

    def test_no_reranking_and_duplicate_queries_preserve_input_order(self):
        index, _, encoder = self.make_index()
        result = index.search_batch(['alpha', 'alpha'], BatchSearchOptions(search=SearchOptions(method=SearchMethod.KEYWORD, limit=1)))
        self.assertEqual([row['query']['original'] for row in result['results']], ['alpha', 'alpha'])
        self.assertEqual(result['results'][0]['results'][0]['id'], 'alpha-first')
        encoder.rerank_pairs.assert_not_called()

    def test_invalid_batch_is_rejected_before_retrieval(self):
        index, keyword, encoder = self.make_index()
        options = BatchSearchOptions(search=SearchOptions(method=SearchMethod.KEYWORD))
        for queries in (['alpha', 2], 'alpha'):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                index.search_batch(queries, options)
        for factory in (
            lambda: BatchSearchOptions(batch_size=0),
            lambda: SearchOptions(candidate_limit=0),
            lambda: SearchOptions(limit=-1),
        ):
            with self.assertRaises(ValueError):
                factory()
        keyword.search.assert_not_called()
        encoder.rerank_pairs.assert_not_called()
        self.assertEqual(index.search_batch([], options)['results'], [])

    def test_jsonl_query_records_and_line_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'queries.jsonl'
            path.write_text(json.dumps('alpha') + '\n' + json.dumps({'id': 'q2', 'query': 'beta'}) + '\n')
            self.assertEqual(read_batch_queries(path), [('1', 'alpha'), ('q2', 'beta')])
            path.write_text('"alpha"\n{"id":"1","query":"beta"}\n')
            with self.assertRaisesRegex(ValueError, ':2:'):
                read_batch_queries(path)
