import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

import httpx

from lib.query import QueryProcessor
from lib.search_utils import (
    API_URL,
    EnhancementMethod,
    QueryEnhancementConfig,
)


def model_plan():
    return {'corrected': 'message dm', 'keyword': 'direct message', 'semantic': 'Find direct messages',
            'corrections': [{'original': 'mesage', 'corrected': 'message'}], 'expansions': ['direct message']}


def envelope(plan=None, **changes):
    body = {'model': 'fixture/model:free', 'choices': [{
        'finish_reason': 'stop', 'message': {'content': json.dumps(model_plan() if plan is None else plan)},
    }]}
    body.update(changes)
    return body


def processor_for(body=None):
    handler = Mock(side_effect=lambda request: httpx.Response(200, json=envelope() if body is None else body))
    return QueryProcessor(api_key='test-key', transport=httpx.MockTransport(handler)), handler


class QueryTests(unittest.TestCase):
    def test_free_model_request_and_validated_plan(self):
        processor, handler = processor_for()
        plan = processor.prepare('mesage dm')
        self.assertEqual(plan.corrected, 'message dm')
        self.assertEqual(plan.keyword, 'mesage dm message direct')
        self.assertEqual(plan.semantic, 'Find direct messages')
        self.assertEqual(plan.corrections, {'mesage': 'message'})
        self.assertEqual(plan.expansions, ['direct message'])
        self.assertEqual(plan.enhancement['status'], 'applied')
        self.assertEqual(plan.enhancement['model'], 'fixture/model:free')
        request = handler.call_args.args[0]
        payload = json.loads(request.content)
        self.assertEqual(str(request.url), API_URL)
        self.assertEqual(request.headers['Authorization'], 'Bearer test-key')
        self.assertEqual(payload['model'], 'openrouter/free')
        self.assertNotIn('models', payload)
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertEqual(json.loads(payload['messages'][1]['content']), {
            'query': 'mesage dm', 'spell_correction': True, 'rewrite': True,
        })
        self.assertEqual(request.extensions['timeout'], {'connect': 10, 'read': 45, 'write': 10, 'pool': 5})

    def test_independent_phase_budgets(self):
        config = QueryEnhancementConfig(connect_timeout_seconds=1, read_timeout_seconds=2,
                                        write_timeout_seconds=3, pool_timeout_seconds=4)
        handler = Mock(return_value=httpx.Response(200, json=envelope()))
        processor = QueryProcessor(config=config, api_key='test-key', transport=httpx.MockTransport(handler))
        processor.prepare('mesage dm')
        self.assertEqual(handler.call_args.args[0].extensions['timeout'],
                         {'connect': 1, 'read': 2, 'write': 3, 'pool': 4})

    def test_stream_may_take_longer_than_one_read_timeout_with_regular_data(self):
        body = json.dumps(envelope()).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                size = (len(body) + 3) // 4
                for start in range(0, len(body), size):
                    time.sleep(0.08)
                    self.wfile.write(body[start:start + size])
                    self.wfile.flush()

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        config = QueryEnhancementConfig(read_timeout_seconds=0.2)
        processor = QueryProcessor(config=config, api_key='test-key')
        with patch('lib.openrouter.API_URL', f'http://127.0.0.1:{server.server_port}'):
            started = time.perf_counter()
            result = processor.prepare('mesage dm')
            duration = time.perf_counter() - started
        self.assertEqual(result.enhancement['status'], 'applied')
        self.assertGreater(duration, config.read_timeout_seconds)

    def test_each_timeout_phase_is_identified_without_private_error_details(self):
        for exception, phase in ((httpx.ConnectTimeout, 'connect'), (httpx.ReadTimeout, 'read'),
                                 (httpx.WriteTimeout, 'write'), (httpx.PoolTimeout, 'pool')):
            handler = Mock(side_effect=exception('private details'))
            processor = QueryProcessor(api_key='test-secret', transport=httpx.MockTransport(handler))
            with self.subTest(phase=phase), self.assertLogs('lib.query', 'WARNING') as logs:
                plan = processor.prepare('private mesage dm')
            self.assertEqual(plan.enhancement['error'], f'OpenRouter {phase} phase timed out')
            self.assertNotIn('private', '\n'.join(logs.output))
            self.assertNotIn('test-secret', '\n'.join(logs.output))

    def test_model_expansions_are_used_in_keyword_retrieval(self):
        body = envelope({'corrected': 'db', 'keyword': 'db', 'semantic': 'database',
                         'corrections': [], 'expansions': ['database']})
        processor, _ = processor_for(body)
        self.assertEqual(processor.prepare('db').keyword, 'db database')

    def test_disabled_method_and_empty_queries_make_no_request(self):
        processor, handler = processor_for()
        for query in ('mesage dm', '', '  '):
            plan = processor.prepare(query, method=None)
            self.assertEqual(plan.corrected, query)
            self.assertEqual(plan.enhancement['status'], 'disabled')
        processor.prepare('')
        handler.assert_not_called()

    def test_rewrite_and_spelling_methods_are_enforced(self):
        processor, handler = processor_for()
        spelling_only = processor.prepare('mesage dm', method=EnhancementMethod.SPELL_CORRECTION)
        self.assertEqual(spelling_only.semantic, 'message dm')
        self.assertEqual(spelling_only.expansions, [])
        rewrite_only = processor.prepare('mesage dm', method=EnhancementMethod.QUERY_REWRITE)
        self.assertEqual(rewrite_only.corrected, 'mesage dm')
        self.assertEqual(rewrite_only.corrections, {})
        request = json.loads(handler.call_args.args[0].content)
        self.assertFalse(json.loads(request['messages'][1]['content'])['spell_correction'])

    def test_missing_key_and_provider_errors_preserve_original_without_rules(self):
        for failure in (None, httpx.ConnectError('private details'), httpx.RemoteProtocolError('private details'), 429):
            if isinstance(failure, Exception):
                handler = Mock(side_effect=failure)
            else:
                handler = Mock(return_value=httpx.Response(429, json={'error': 'private details'}))
            processor = QueryProcessor(api_key='' if failure is None else 'test-secret',
                                       transport=httpx.MockTransport(handler))
            with self.subTest(failure=type(failure).__name__), self.assertLogs('lib.query', 'WARNING') as logs:
                plan = processor.prepare('private mesage dm')
            self.assertEqual(plan.corrected, 'private mesage dm')
            self.assertEqual(plan.corrections, {})
            self.assertEqual(plan.expansions, [])
            self.assertEqual(plan.enhancement['status'], 'unavailable')
            self.assertNotIn('private', '\n'.join(logs.output))
            self.assertNotIn('test-secret', '\n'.join(logs.output))
            if failure is None:
                handler.assert_not_called()

    def test_malformed_or_truncated_responses_are_rejected(self):
        invalid_pair = dict(model_plan(), corrections=[{'original': 'not in query', 'corrected': 'message'}])
        invalid_expansion = dict(model_plan(), expansions=[3])
        invalid_field = dict(model_plan(), semantic='')
        for body in (envelope(invalid_pair), envelope(invalid_expansion), envelope(invalid_field),
                     envelope(choices=[]), envelope(choices=[1]), [],
                     envelope(choices=[{'finish_reason': 'length', 'message': {'content': '{}'}}]),
                     envelope(choices=[{'message': {'content': '[]'}}])):
            processor, _ = processor_for(body)
            with self.subTest(body=type(body).__name__), self.assertLogs('lib.query', 'WARNING'):
                plan = processor.prepare('mesage dm')
                self.assertEqual(plan.enhancement['status'], 'unavailable')
                self.assertEqual(plan.semantic, 'mesage dm')

    def test_configuration_rejects_paid_models_and_invalid_budgets(self):
        cases = [{'model': 'provider/paid-model'}, {'model': None}, {'max_tokens': 0}]
        cases.extend({f'{phase}_timeout_seconds': value}
                     for phase in ('connect', 'read', 'write', 'pool') for value in (0, float('nan')))
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                QueryEnhancementConfig(**changes)
        self.assertEqual(QueryEnhancementConfig(model='provider/model:free').model, 'provider/model:free')
        with self.assertRaises(ValueError):
            QueryProcessor(api_key='').prepare(None)
