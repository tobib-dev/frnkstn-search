import json
import tempfile
import unittest
from math import log2
from pathlib import Path
from unittest.mock import Mock

from lib.corpus import read_corpus
from lib.evaluation import EvaluationCase, evaluate_results, ranking_metrics, read_evaluation_cases, run_evaluation
from lib.search_utils import (
    BatchSearchOptions,
    DEFAULT_EVAL_PATH,
    EvaluationOptions, EvaluationMethod,
    RerankMethod,
    SearchOptions,
)


class EvaluationTests(unittest.TestCase):
    def test_metrics_match_hand_calculated_graded_ranking(self):
        metrics = ranking_metrics(['x', 'b', 'a'], {'a': 3, 'b': 1}, 3)
        self.assertAlmostEqual(metrics['precision@3'], 2/3)
        self.assertEqual(metrics['recall@3'], 1)
        self.assertAlmostEqual(metrics['f1@3'], 0.8)
        self.assertEqual(metrics['mrr@3'], 1/2)
        self.assertAlmostEqual(metrics['ap@3'], (1/2 + 2/3)/2)
        self.assertAlmostEqual(metrics['ndcg@3'], (1/log2(3) + 7/log2(4))/(7 + 1/log2(3)))

    def test_f1_is_averaged_per_query_and_not_recomputed_from_macro_metrics(self):
        cases = [EvaluationCase('q1', 'one', {'a': 1}),
                 EvaluationCase('q2', 'two', {'a': 1, 'b': 1, 'c': 1, 'd': 1})]
        responses = [{'query': 'one', 'results': [{'id': 'a'}, {'id': 'x'}]},
                     {'query': 'two', 'results': [{'id': 'a'}, {'id': 'b'}]}]
        result = evaluate_results(cases, responses, cutoffs=(2,))
        self.assertAlmostEqual(result['metrics']['f1@2'], 2/3)
        p, r = result['metrics']['precision@2'], result['metrics']['recall@2']
        self.assertNotAlmostEqual(result['metrics']['f1@2'], 2*p*r/(p+r))

    def test_duplicate_hits_receive_no_extra_credit_or_rank_compression(self):
        metrics = ranking_metrics(['a', 'a', 'b'], {'a': 3, 'b': 1}, 3)
        self.assertEqual(metrics['precision@3'], 2/3)
        self.assertEqual(metrics['recall@3'], 1)
        self.assertAlmostEqual(metrics['f1@3'], 0.8)
        self.assertAlmostEqual(metrics['ap@3'], (1 + 2/3)/2)
        self.assertLess(metrics['ndcg@3'], 1)
        short = ranking_metrics(['a'], {'a': 3, 'b': 1}, 5)
        self.assertEqual(short['precision@5'], 1/5)
        self.assertEqual(short['recall@5'], 1/2)
        self.assertEqual(short['ap@5'], 1/2)
        self.assertTrue(all(value == 0 for value in ranking_metrics([], {'a': 3}, 3).values()))
        self.assertTrue(all(value == 0 for value in ranking_metrics(['x'], {}, 3).values()))

    def test_aggregate_metrics_latency_and_query_id_alignment(self):
        cases = [EvaluationCase('q1', 'first', {'a': 3}), EvaluationCase('q2', 'second', {'b': 3})]
        responses = {'results': [
            {'query_id': 'q2', 'query': 'second', 'results': [{'id': 'wrong'}], 'duration_ms': 30},
            {'query_id': 'q1', 'query': 'first', 'results': [{'id': 'a'}], 'duration_ms': 10},
        ]}
        report = evaluate_results(cases, responses, cutoffs=(1,))
        self.assertTrue(all(value == 0.5 for value in report['metrics'].values()))
        self.assertEqual(report['latency_ms'], {'count': 2, 'mean': 20, 'p50': 20, 'p95': 29})
        self.assertEqual([row['id'] for row in report['per_query']], ['q1', 'q2'])

    def test_invalid_judgments_results_and_query_mismatch_are_rejected(self):
        for relevance in ({'a': True}, {'a': -1}, {'a': 4}, {'': 1}, []):
            with self.subTest(relevance=relevance), self.assertRaises(ValueError):
                EvaluationCase('q', 'query', relevance)
        cases = [EvaluationCase('q', 'query', {'a': 3})]
        for response in ([], [{'query': 'other', 'results': []}],
                         [{'query': 'query', 'results': [], 'duration_ms': float('nan')}],
                         [{'query': 'query', 'results': [], 'query_id': 'wrong'}]):
            with self.subTest(response=repr(response)), self.assertRaises(ValueError):
                evaluate_results(cases, response)
        with self.assertRaises(ValueError):
            evaluate_results(cases, [{'query': 'query', 'results': []}], cutoffs=(0,))

    def test_run_evaluation_batches_queries_without_enhancement_by_default(self):
        index = Mock()
        index.search_batch.return_value = {'duration_ms': 50, 'results': [
            {'query': {'original': 'query', 'enhancement': {'status': 'disabled'}},
             'duration_ms': 20, 'results': [{'id': 'a'}]},
        ]}
        options = EvaluationOptions(method=EvaluationMethod.JUDGMENTS, search=SearchOptions(enhancement=None, rerank=RerankMethod.CROSS_ENCODER), cutoffs=(1, 3))
        result = run_evaluation(index, [EvaluationCase('q', 'query', {'a': 3})], options)
        index.search_batch.assert_called_once_with(['query'], BatchSearchOptions(
            search=SearchOptions(limit=3, enhancement=None, rerank=RerankMethod.CROSS_ENCODER, explain=True),
        ))
        self.assertEqual(result['metrics']['recall@3'], 1)
        self.assertEqual(result['enhancement_status'], {'disabled': 1})
        self.assertEqual(result['search_duration_ms'], 50)

    def test_starter_judgments_reference_real_corpus_ids_and_validate_duplicates(self):
        cases = read_evaluation_cases(DEFAULT_EVAL_PATH)
        corpus = read_corpus(DEFAULT_EVAL_PATH.parents[1]/'corpus/messages.jsonl')
        ids = {document['id'] for document in corpus}
        self.assertEqual(len(cases), 12)
        self.assertTrue(all(set(case.relevance) <= ids for case in cases))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'queries.jsonl'
            line = json.dumps({'id': 'q', 'query': 'query', 'relevance': {}})
            path.write_text(line + '\n' + line + '\n')
            with self.assertRaisesRegex(ValueError, ':2:'):
                read_evaluation_cases(path)
