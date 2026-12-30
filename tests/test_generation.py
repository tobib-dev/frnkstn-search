import json
import signal
import time
import unittest
from dataclasses import replace
from unittest.mock import Mock

import httpx

from lib.corpus import client_fetch, read_corpus
from lib.generation import GenerationError, ResultGenerator
from lib.openrouter import OpenRouterClient, OpenRouterError
from lib.phases import SearchPhaseTimeout, remaining_seconds
from lib.search import SearchIndex
from lib.search_utils import (
    DEFAULT_CORPUS_PATH, GENERATION_PROMPT, GenerationConfig, GenerationMethod,
    GenerationOptions, QueryEnhancementConfig, SearchMethod, SearchOptions,
    SearchTimeoutConfig,
)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        corpus = read_corpus(DEFAULT_CORPUS_PATH)
        self.dm = dict(corpus[0], content='Enable pgvector before starting indexing.')
        self.channel = dict(next(doc for doc in corpus if doc['message_type'] == 'channel_message'),
                            content='The staging database needs a backup before deployment.')
        self.hits = [self.dm, self.channel]

    def valid_result(self):
        return {'answer': [{'text': 'Enable pgvector before indexing.', 'evidence': [
            {'source': 'S1', 'quote': 'Enable pgvector before starting indexing.'}]}],
            'summary': [{'text': 'Back up the staging database before deployment.', 'evidence': [
                {'source': 'S2', 'quote': 'needs a backup before deployment.'}]}],
            'insufficient_evidence': False}

    def make_generator(self, result=None, *, hits=None, config=None, timeouts=None):
        self.requests = []
        def respond(request):
            self.requests.append(json.loads(request.content))
            return httpx.Response(200, json={'model': 'test/model:free', 'choices': [
                {'message': {'content': json.dumps(result if result is not None else self.valid_result())}}]})
        client = OpenRouterClient(api_key='fake', transport=httpx.MockTransport(respond))
        index = Mock()
        index.timeouts = timeouts or SearchTimeoutConfig()
        def retrieve(query, options):
            return {'query': {'original': query, 'semantic': 'expanded model query'},
                    'results': self.hits if hits is None else hits, 'phases': [], 'duration_ms': 2}
        index.search.side_effect = retrieve
        return ResultGenerator(index, config=config, client=client)

    def test_combined_response_has_local_citations_exact_spans_and_client_routes(self):
        generator = self.make_generator()
        result = generator.generate('How do I prepare the database?')
        self.assertEqual(result['answer'], 'Enable pgvector before indexing. [1]')
        self.assertEqual(result['summary'], '- Back up the staging database before deployment. [2]')
        self.assertEqual(result['generation']['status'], 'applied')
        self.assertEqual(result['generation']['model'], 'test/model:free')
        self.assertEqual(result['end_to_end_timeout_seconds'], 45)
        self.assertEqual(result['search_duration_ms'], 2)
        self.assertGreaterEqual(result['duration_ms'], result['generation_duration_ms'])
        self.assertEqual(result['phases'][-1]['scope'], 'generation')
        for citation, hit in zip(result['citations'], self.hits):
            self.assertEqual(citation['id'], hit['id'])
            self.assertEqual(citation['client_fetch'], client_fetch(hit))
        for statement in result['answer_statements'] + result['summary_statements']:
            for evidence in statement['evidence']:
                hit = self.hits[evidence['citation'] - 1]
                self.assertEqual(hit['content'][evidence['start']:evidence['end']], evidence['quote'])
        options = generator.index.search.call_args.args[1]
        self.assertTrue(options.explain)

    def test_payload_uses_original_query_opaque_ids_and_content_only(self):
        self.make_generator().generate('original question')
        payload = self.requests[0]
        data = json.loads(payload['messages'][1]['content'])
        self.assertEqual(data, {'query': 'original question', 'task': 'result',
                                'requested_sections': ['answer', 'summary'], 'sources': [
            {'id': 'S1', 'content': self.dm['content']}, {'id': 'S2', 'content': self.channel['content']}]})
        self.assertEqual(payload['messages'][0]['content'], GENERATION_PROMPT)
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertTrue(payload['provider']['require_parameters'])
        self.assertNotIn(self.dm['dm_id'], json.dumps(payload))

    def test_answer_and_summary_methods_return_only_the_requested_section(self):
        for method, excluded in ((GenerationMethod.ANSWER, 'summary'), (GenerationMethod.SUMMARY, 'answer')):
            with self.subTest(method=method):
                response = self.valid_result()
                response[excluded] = []
                generator = self.make_generator(response)
                result = (generator.answer('query') if method == GenerationMethod.ANSWER
                          else generator.summarize('query'))
                self.assertIsNone(result[excluded])
                self.assertEqual(result['generation']['method'], method)
                self.assertEqual(len(result['citations']), 1)

    def test_no_results_or_blank_content_skips_provider(self):
        for hits in ([], [dict(self.dm, content='   ')]):
            with self.subTest(hits=hits):
                result = self.make_generator(hits=hits).generate('question')
                self.assertTrue(result['insufficient_evidence'])
                self.assertEqual(result['generation']['status'], 'no_results')
                self.assertEqual(result['citations'], [])
                self.assertEqual(self.requests, [])

    def test_insufficient_and_partial_evidence_are_explicit(self):
        result = self.make_generator({'answer': [], 'summary': [], 'insufficient_evidence': True}).generate('query')
        self.assertEqual(result['generation']['status'], 'insufficient_evidence')
        partial = self.valid_result()
        partial.update(summary=[], insufficient_evidence=True)
        result = self.make_generator(partial).generate('query')
        self.assertEqual(result['generation']['status'], 'partial')
        self.assertEqual(len(result['citations']), 1)

    def test_invalid_citations_and_quotes_fail_closed(self):
        for evidence in ([], [{'source': 'S99', 'quote': 'Enable pgvector'}],
                         [{'source': 'S1', 'quote': 'invented quote'}],
                         [{'source': 'S1', 'quote': 'needs a backup before deployment.'}],
                         [{'source': True, 'quote': 'Enable pgvector'}],
                         [{'source': 'S1', 'quote': ' '}],
                         [{'source': 'S1', 'quote': 'Enable pgvector', 'url': 'invented'}]):
            with self.subTest(evidence=evidence):
                response = self.valid_result()
                response['answer'][0]['evidence'] = evidence
                with self.assertRaises(GenerationError):
                    self.make_generator(response).generate('question')

    def test_invalid_response_shapes_and_fabricated_inline_citations_are_rejected(self):
        variants = [dict(self.valid_result(), extra='x'), dict(self.valid_result(), insufficient_evidence=1),
                    dict(self.valid_result(), answer=[]), dict(self.valid_result(), summary='text')]
        for text in ('', 'Statement [999]', 'Statement [S99]', 'x' * 2001):
            variant = self.valid_result()
            variant['answer'][0]['text'] = text
            variants.append(variant)
        for response in variants:
            with self.subTest(response=response), self.assertRaises(GenerationError):
                self.make_generator(response).generate('query')
        with self.assertRaises(GenerationError):
            self.make_generator().answer('query')

    def test_duplicate_results_are_one_context_source_and_do_not_duplicate_citations(self):
        response = self.valid_result()
        response['summary'] = response['answer']
        result = self.make_generator(response, hits=[self.dm, self.dm]).generate('query')
        self.assertEqual(result['generation']['context']['source_count'], 1)
        self.assertEqual(len(result['citations']), 1)

    def test_context_is_bounded_and_offsets_track_matched_passage(self):
        content = 'x' * 500 + self.dm['content'] + 'y' * 500
        hit = dict(self.dm, content=content, matched_chunk={'text': self.dm['content']})
        response = self.valid_result()
        response['summary'] = response['answer']
        config = GenerationConfig(max_source_chars=60, max_context_chars=60)
        result = self.make_generator(response, hits=[hit, self.channel], config=config).generate('query')
        citation = result['citations'][0]
        self.assertEqual(citation['start'], 500)
        self.assertEqual(citation['end'], 560)
        self.assertTrue(citation['truncated'])
        self.assertEqual(result['answer_statements'][0]['evidence'][0]['start'], 500)
        self.assertEqual(result['generation']['context']['omitted_count'], 1)
        self.assertLessEqual(result['generation']['context']['character_count'], 60)

    def test_reranked_passage_has_priority_over_the_original_matched_chunk(self):
        content = 'old evidence. ' + 'x' * 500 + self.dm['content']
        hit = dict(self.dm, content=content, matched_chunk={'text': 'old evidence.'},
                   rerank={'passage': self.dm['content']})
        response = self.valid_result()
        response['summary'] = response['answer']
        result = self.make_generator(response, hits=[hit], config=GenerationConfig(max_source_chars=60)).generate('query')
        self.assertEqual(result['citations'][0]['start'], content.index(self.dm['content']))

    def test_unseen_truncated_text_cannot_be_quoted(self):
        with self.assertRaises(GenerationError):
            self.make_generator(config=GenerationConfig(max_source_chars=5)).generate('query')

    def test_legacy_documents_have_explicitly_unavailable_client_lookup(self):
        response = self.valid_result()
        response['summary'] = response['answer']
        hit = {'id': 'legacy', 'content': self.dm['content']}
        result = self.make_generator(response, hits=[hit]).generate('query')
        self.assertIsNone(result['citations'][0]['client_fetch'])

    def test_invalid_message_routing_is_rejected_before_provider_call(self):
        generator = self.make_generator(hits=[dict(self.dm, dm_id='invalid')])
        with self.assertRaises(ValueError):
            generator.generate('query')
        self.assertEqual(self.requests, [])

    def test_configuration_and_empty_query_validation(self):
        for changes in ({'max_sources': 0}, {'max_context_chars': True}, {'request': 'invalid'},
                        {'max_quote_chars': -1}, {'max_source_chars': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                GenerationConfig(**changes)
        with self.assertRaises(ValueError):
            GenerationOptions(method='unknown')
        with self.assertRaises(ValueError):
            GenerationOptions(search={})
        generator = self.make_generator()
        for query in ('', '   ', None):
            with self.subTest(query=query), self.assertRaises(ValueError):
                generator.generate(query)
        generator.index.search.assert_not_called()

    def test_validation_repair_is_bounded_and_has_no_uncited_fallback(self):
        generator = self.make_generator()
        invalid = self.valid_result()
        invalid['summary'] = []
        generator.client = Mock()
        generator.client.request.side_effect = [(invalid, 'first/model:free'),
                                               (self.valid_result(), 'second/model:free')]
        report = generator.generate('query')
        self.assertEqual(report['generation']['attempts'], 2)
        self.assertEqual(report['generation']['model'], 'second/model:free')
        payload = generator.client.request.call_args.args[0]
        self.assertIn('validation_error', json.loads(payload['messages'][1]['content']))
        self.assertEqual(len([event for event in report['phases'] if event['scope'] == 'generation']), 1)
        generator = self.make_generator(invalid, config=GenerationConfig(max_attempts=1))
        with self.assertRaises(GenerationError):
            generator.generate('query')
        self.assertEqual(len(self.requests), 1)

    def test_provider_failure_propagates_without_fabricated_answer(self):
        generator = self.make_generator()
        generator.client = Mock()
        generator.client.request.side_effect = OpenRouterError('OpenRouter returned HTTP 429')
        with self.assertRaisesRegex(OpenRouterError, 'HTTP 429'):
            generator.generate('query')

    def test_enhancement_and_generation_share_the_llm_allowance(self):
        generator = self.make_generator()
        response = {'phases': [{'phase': 'llm_generation', 'duration_ms': 7000}]}
        phases = generator._generation_phases(response)
        self.assertEqual(phases.config.llm_generation_seconds, 13)
        response['phases'][0]['duration_ms'] = 20000
        with self.assertRaises(SearchPhaseTimeout):
            generator._generation_phases(response)
        generator.timeouts = replace(generator.timeouts, llm_generation_seconds=None)
        self.assertIsNone(generator._generation_phases(response).config.llm_generation_seconds)

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX timers')
    def test_generation_timeout_propagates_and_restores_deadlines(self):
        generator = self.make_generator(timeouts=SearchTimeoutConfig(llm_generation_seconds=0.02))
        generator.client = Mock()
        generator.client.request.side_effect = lambda payload: time.sleep(0.2)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            generator.generate('query')
        self.assertEqual(caught.exception.phase, 'llm_generation')
        self.assertIsNone(remaining_seconds())

    @unittest.skipUnless(hasattr(signal, 'setitimer'), 'requires POSIX timers')
    def test_search_and_generation_share_one_end_to_end_deadline(self):
        timeouts = SearchTimeoutConfig(end_to_end_seconds=0.05, llm_generation_seconds=0.02,
            embedding_seconds=None, retrieval_seconds=None, fusion_seconds=None, reranking_seconds=None)
        keyword = Mock()
        def retrieve(*args, **kwargs):
            time.sleep(0.04)
            return self.hits
        keyword.search.side_effect = retrieve
        index = SearchIndex(keyword, None, timeouts=timeouts)
        generator = ResultGenerator(index, client=Mock())
        generator.client.request.side_effect = lambda payload: time.sleep(0.03)
        with self.assertRaises(SearchPhaseTimeout) as caught:
            generator.generate('query', GenerationOptions(search=SearchOptions(
                method=SearchMethod.KEYWORD, enhancement=None)))
        self.assertEqual(caught.exception.phase, 'end_to_end')
        self.assertIsNone(remaining_seconds())
