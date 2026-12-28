import io
import json
import unittest
from urllib.error import HTTPError, URLError
from http.client import IncompleteRead
from unittest.mock import Mock

from lib.query import QueryProcessor
from lib.search_utils import API_URL, QueryEnhancementConfig


def model_plan():
    return {
        'corrected': 'message dm', 'keyword': 'direct message',
        'semantic': 'Find direct messages',
        'corrections': [{'original': 'mesage', 'corrected': 'message'}],
        'expansions': ['direct message'],
    }


def response(plan=None, **changes):
    body = {'model': 'fixture/model:free', 'choices': [{
        'finish_reason': 'stop', 'message': {'content': json.dumps(model_plan() if plan is None else plan)},
    }]}
    body.update(changes)
    return io.BytesIO(json.dumps(body).encode())


class QueryTests(unittest.TestCase):
    def test_free_model_request_and_validated_plan(self):
        transport = Mock(return_value=response())
        processor = QueryProcessor(api_key='test-key', transport=transport)
        plan = processor.prepare('mesage dm')
        self.assertEqual(plan.corrected, 'message dm')
        self.assertEqual(plan.keyword, 'mesage dm message direct')
        self.assertEqual(plan.semantic, 'Find direct messages')
        self.assertEqual(plan.corrections, {'mesage': 'message'})
        self.assertEqual(plan.expansions, ['direct message'])
        self.assertEqual(plan.enhancement['status'], 'applied')
        self.assertEqual(plan.enhancement['model'], 'fixture/model:free')
        request = transport.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, API_URL)
        self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
        self.assertEqual(payload['model'], 'openrouter/free')
        self.assertNotIn('models', payload)
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertEqual(json.loads(payload['messages'][1]['content']), {
            'query': 'mesage dm', 'spell_correction': True, 'rewrite': True,
        })
        self.assertEqual(transport.call_args.kwargs['timeout'], 45)

    def test_model_expansions_are_used_in_keyword_retrieval(self):
        plan = {'corrected': 'db', 'keyword': 'db', 'semantic': 'database',
                'corrections': [], 'expansions': ['database']}
        processor = QueryProcessor(api_key='test-key', transport=Mock(return_value=response(plan)))
        self.assertEqual(processor.prepare('db').keyword, 'db database')

    def test_disable_flags_and_empty_queries_make_no_request(self):
        transport = Mock()
        processor = QueryProcessor(api_key='test-key', transport=transport)
        for query in ('mesage dm', '', '  '):
            plan = processor.prepare(query, correct=False, rewrite=False)
            self.assertEqual(plan.corrected, query)
            self.assertEqual(plan.enhancement['status'], 'disabled')
        processor.prepare('')
        transport.assert_not_called()

    def test_rewrite_and_spelling_flags_are_enforced(self):
        transport = Mock(side_effect=lambda *args, **kwargs: response())
        processor = QueryProcessor(api_key='test-key', transport=transport)
        spelling_only = processor.prepare('mesage dm', rewrite=False)
        self.assertEqual(spelling_only.semantic, 'message dm')
        self.assertEqual(spelling_only.expansions, [])
        rewrite_only = processor.prepare('mesage dm', correct=False)
        self.assertEqual(rewrite_only.corrected, 'mesage dm')
        self.assertEqual(rewrite_only.corrections, {})
        request = json.loads(transport.call_args.args[0].data)
        self.assertFalse(json.loads(request['messages'][1]['content'])['spell_correction'])

    def test_missing_key_and_provider_errors_preserve_original_without_rules(self):
        for failure in (None, URLError('private diagnostic'), TimeoutError(), IncompleteRead(b''),
                        HTTPError(API_URL, 429, 'private diagnostic', {}, None)):
            transport = Mock(side_effect=failure)
            processor = QueryProcessor(api_key='' if failure is None else 'test-secret', transport=transport)
            with self.assertLogs('lib.query', level='WARNING') as logs:
                plan = processor.prepare('private mesage dm')
            self.assertEqual(plan.corrected, 'private mesage dm')
            self.assertEqual(plan.corrections, {})
            self.assertEqual(plan.expansions, [])
            self.assertEqual(plan.enhancement['status'], 'unavailable')
            self.assertNotIn('test-secret', '\n'.join(logs.output))
            self.assertNotIn('private', '\n'.join(logs.output))
            if failure is None:
                transport.assert_not_called()

    def test_malformed_or_truncated_responses_are_rejected(self):
        invalid_pair = dict(model_plan(), corrections=[{'original': 'not in query', 'corrected': 'message'}])
        invalid_expansion = dict(model_plan(), expansions=[3])
        invalid_field = dict(model_plan(), semantic='')
        for body in (response(invalid_pair), response(invalid_expansion), response(invalid_field),
                     response(choices=[]), response(choices=[1]), io.BytesIO(b'not json'),
                     response(choices=[{'finish_reason': 'length', 'message': {'content': '{}'}}]),
                     response(choices=[{'message': {'content': '[]'}}])):
            with self.subTest(body=body), self.assertLogs('lib.query', level='WARNING'):
                plan = QueryProcessor(api_key='test-key', transport=Mock(return_value=body)).prepare('mesage dm')
                self.assertEqual(plan.enhancement['status'], 'unavailable')
                self.assertEqual(plan.semantic, 'mesage dm')

    def test_configuration_rejects_paid_models_and_invalid_budgets(self):
        for changes in ({'model': 'provider/paid-model'}, {'model': None}, {'timeout_seconds': 0},
                        {'timeout_seconds': float('nan')}, {'max_tokens': 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                QueryEnhancementConfig(**changes)
        self.assertEqual(QueryEnhancementConfig(model='provider/model:free').model, 'provider/model:free')
        with self.assertRaises(ValueError):
            QueryProcessor(api_key='').prepare(None)
