import signal
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from lib.phases import SearchPhases, SearchPhaseTimeout, check_deadline, remaining_seconds
from lib.query import QueryPlan, QueryProcessor
from lib.search import SearchIndex
from lib.search_utils import (
    BatchSearchOptions,
    RerankMethod,
    SEARCH_PHASES,
    SearchMethod,
    SearchOptions,
    SearchTimeoutConfig,
)


class PhaseTests(unittest.TestCase):
    def test_stage_scopes_reset_their_own_allowances(self):
        phases = SearchPhases(SearchTimeoutConfig(
            embedding_seconds=0.15, retrieval_seconds=0.15, fusion_seconds=0.15, reranking_seconds=0.15,
        ))
        started = time.perf_counter()
        for name in ('embedding', 'retrieval', 'fusion', 'reranking'):
            with phases.phase(name):
                self.assertGreater(remaining_seconds(), 0.1)
                time.sleep(0.06)
        self.assertGreater(time.perf_counter() - started, 0.15)
        self.assertEqual([event['status'] for event in phases.events], ['ok'] * 4)
        self.assertIsNone(remaining_seconds())

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_timeout_interrupts_blocking_python_io_and_restores_signal_state(self):
        previous = signal.getsignal(signal.SIGALRM)
        phases = SearchPhases(SearchTimeoutConfig(embedding_seconds=0.03))
        started = time.perf_counter()
        with self.assertRaises(SearchPhaseTimeout) as caught:
            with phases.phase('embedding'):
                time.sleep(0.3)
        self.assertLess(time.perf_counter() - started, 0.2)
        self.assertEqual(caught.exception.phase, 'embedding')
        self.assertEqual(caught.exception.to_dict()['timeout_seconds'], 0.03)
        self.assertEqual(phases.events[0]['status'], 'timed_out')
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        self.assertIsNone(remaining_seconds())

    def test_worker_threads_use_cooperative_checks_without_leaking_context(self):
        def run():
            phases = SearchPhases(SearchTimeoutConfig(embedding_seconds=0.01))
            with self.assertRaises(SearchPhaseTimeout):
                with phases.phase('embedding'):
                    time.sleep(0.025)
                    check_deadline()
            self.assertIsNone(remaining_seconds())
            return phases.events
        with ThreadPoolExecutor(max_workers=1) as pool:
            events = pool.submit(run).result()
        self.assertEqual(events[0]['status'], 'timed_out')
        self.assertIsNone(remaining_seconds())

    def test_disabled_budgets_and_other_errors_remain_distinct(self):
        phases = SearchPhases(SearchTimeoutConfig(embedding_seconds=None))
        with phases.phase('embedding'):
            self.assertIsNone(remaining_seconds())
        with self.assertRaises(ValueError):
            with phases.phase('retrieval'):
                raise ValueError('fixture failure')
        self.assertEqual([event['status'] for event in phases.events], ['ok', 'error'])
        self.assertIsNone(remaining_seconds())
        for changes in ({'embedding_seconds': 0}, {'retrieval_seconds': -1},
                        {'reranking_seconds': float('inf')}, {'llm_generation_seconds': True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                SearchTimeoutConfig(**changes)


class SearchPhaseTests(unittest.TestCase):
    def make_index(self, config):
        keyword, semantic = Mock(), Mock()
        keyword.search.return_value = [{'id': '1', 'content': 'fixture', 'score': 2}]
        semantic.embed_query.return_value = 'fixture-vector'
        semantic.search_by_vector.return_value = [{'id': '1', 'content': 'fixture', 'score': 0.8}]
        processor = Mock(spec=QueryProcessor)
        processor.prepare.side_effect = lambda query, **kwargs: QueryPlan(query, query, query, query, {}, [])
        reranker = Mock()
        reranker.rerank.side_effect = lambda query, hits, **kwargs: hits
        reranker.rerank_batch.side_effect = lambda groups, **kwargs: [hits for _, hits in groups]
        return SearchIndex(keyword, semantic, processor=processor, reranker=reranker, timeouts=config)

    def test_response_reports_each_executed_search_stage(self):
        index = self.make_index(SearchTimeoutConfig())
        result = index.search('fixture', SearchOptions(limit=1, rerank=RerankMethod.CROSS_ENCODER, explain=True))
        self.assertEqual([event['phase'] for event in result['phases']],
                         ['llm_generation', 'embedding', 'retrieval', 'fusion', 'reranking'])
        self.assertTrue(all(event['status'] == 'ok' for event in result['phases']))
        index.semantic.search_by_vector.assert_called_once_with('fixture-vector', 50, include_chunks=True)

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_embedding_timeout_prevents_retrieval(self):
        index = self.make_index(SearchTimeoutConfig(embedding_seconds=0.03))
        index.semantic.embed_query.side_effect = lambda query: time.sleep(0.3)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            index.search('fixture')
        self.assertEqual(caught.exception.phase, 'embedding')
        index.keyword.search.assert_not_called()
        index.semantic.search_by_vector.assert_not_called()

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_llm_timeout_keeps_original_query_and_marks_degradation(self):
        index = self.make_index(SearchTimeoutConfig(llm_generation_seconds=0.03))
        index.processor.prepare.side_effect = lambda *args, **kwargs: time.sleep(0.3)
        response = index.search('fixture', SearchOptions(method=SearchMethod.KEYWORD, limit=1, explain=True))
        self.assertEqual(response['query']['enhancement']['status'], 'timed_out')
        self.assertEqual(response['query']['enhancement']['phase'], 'llm_generation')
        self.assertEqual(response['query']['corrected'], 'fixture')
        self.assertEqual([event['status'] for event in response['phases']], ['timed_out', 'ok'])
        index.keyword.search.assert_called_once_with('fixture', 1, include_chunks=True)

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_reranking_timeout_is_not_silently_returned_as_reranked_results(self):
        index = self.make_index(SearchTimeoutConfig(reranking_seconds=0.03))
        index.reranker.rerank.side_effect = lambda *args, **kwargs: time.sleep(0.3)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            index.search('fixture', SearchOptions(rerank=RerankMethod.CROSS_ENCODER))
        self.assertEqual(caught.exception.phase, 'reranking')

    def test_batch_records_a_separate_shared_reranking_stage(self):
        index = self.make_index(SearchTimeoutConfig())
        response = index.search_batch(['first', 'second'], BatchSearchOptions(search=SearchOptions(method=SearchMethod.KEYWORD, limit=1, rerank=RerankMethod.CROSS_ENCODER)))
        for row in response['results']:
            self.assertEqual(row['phases'][-1]['phase'], 'reranking')
            self.assertEqual(row['phases'][-1]['scope'], 'batch')
        index.reranker.rerank_batch.assert_called_once()


class EndToEndTimeoutTests(unittest.TestCase):
    def total_only(self, seconds):
        return SearchTimeoutConfig(end_to_end_seconds=seconds, **{
            f"{phase}_seconds": None for phase in SEARCH_PHASES
        })

    def test_default_allocations_sum_to_45_and_excess_is_rejected(self):
        config = SearchTimeoutConfig()
        self.assertEqual(config.end_to_end_seconds, 45)
        self.assertEqual(sum(config.budget(phase) for phase in SEARCH_PHASES), 45)
        with self.assertRaisesRegex(ValueError, "combined stage budgets"):
            SearchTimeoutConfig(llm_generation_seconds=21)
        with self.assertRaises(ValueError):
            SearchTimeoutConfig(end_to_end_seconds=0)

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_total_deadline_spans_multiple_stages_and_restores_signals(self):
        phases = SearchPhases(self.total_only(0.05))
        previous = signal.getsignal(signal.SIGALRM)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            with phases.search():
                with phases.phase('embedding'):
                    time.sleep(0.03)
                with phases.phase('retrieval'):
                    time.sleep(0.03)
        self.assertEqual(caught.exception.phase, 'end_to_end')
        self.assertEqual(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        self.assertIsNone(remaining_seconds())

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_total_expiry_during_generation_does_not_fall_back(self):
        index = SearchPhaseTests().make_index(self.total_only(0.03))
        index.processor.prepare.side_effect = lambda *args, **kwargs: time.sleep(0.3)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            index.search('fixture', SearchOptions(method=SearchMethod.KEYWORD))
        self.assertEqual(caught.exception.phase, 'end_to_end')
        index.keyword.search.assert_not_called()
        self.assertIsNone(remaining_seconds())

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_shorter_generation_timeout_preserves_outer_deadline(self):
        config = self.total_only(0.3)
        from dataclasses import replace
        config = replace(config, llm_generation_seconds=0.03)
        index = SearchPhaseTests().make_index(config)
        index.processor.prepare.side_effect = lambda *args, **kwargs: time.sleep(0.3)
        result = index.search('fixture', SearchOptions(method=SearchMethod.KEYWORD, limit=1, explain=True))
        self.assertEqual(result['query']['enhancement']['status'], 'timed_out')
        self.assertEqual(result['query']['enhancement']['phase'], 'llm_generation')
        self.assertEqual(result['end_to_end_timeout_seconds'], 0.3)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX interval timers')
    def test_batch_queries_share_the_overall_deadline(self):
        index = SearchPhaseTests().make_index(self.total_only(0.05))
        def retrieve(*args, **kwargs):
            time.sleep(0.03)
            return [{'id': '1', 'content': 'fixture', 'score': 1}]
        index.keyword.search.side_effect = retrieve
        with self.assertRaises(SearchPhaseTimeout) as caught:
            index.search_batch(['first', 'second'], BatchSearchOptions(search=SearchOptions(method=SearchMethod.KEYWORD, limit=1, rerank=RerankMethod.CROSS_ENCODER)))
        self.assertEqual(caught.exception.phase, 'end_to_end')
        index.reranker.rerank_batch.assert_not_called()
        self.assertIsNone(remaining_seconds())

    def test_worker_deadline_checks_honor_total_even_when_phase_is_disabled(self):
        def run():
            phases = SearchPhases(self.total_only(0.01))
            with phases.search():
                with phases.phase('embedding'):
                    time.sleep(0.025)
                    check_deadline()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaises(SearchPhaseTimeout) as caught:
                pool.submit(run).result()
        self.assertEqual(caught.exception.phase, 'end_to_end')
