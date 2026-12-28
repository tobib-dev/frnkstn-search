import unittest
from unittest.mock import patch

from lib.timing import log_duration


class TimingTests(unittest.TestCase):
    def test_duration_is_logged_and_included_in_result(self):
        @log_duration('search', include_in_result=True)
        def search():
            return {'results': []}

        with patch('lib.timing.perf_counter', side_effect=[10, 10.125]), self.assertLogs(__name__, 'INFO') as logs:
            result = search()
        self.assertEqual(result['duration_ms'], 125)
        self.assertIn('duration_ms=125.000 status=ok result_count=0', logs.output[0])

    def test_backend_list_shape_is_preserved(self):
        @log_duration('backend')
        def search():
            return [{'id': '1'}]

        self.assertEqual(search(), [{'id': '1'}])

    def test_failure_duration_is_logged_without_error_contents(self):
        @log_duration('backend')
        def search():
            raise RuntimeError('private query content')

        with patch('lib.timing.perf_counter', side_effect=[10, 10.5]), self.assertLogs(__name__, 'WARNING') as logs:
            with self.assertRaises(RuntimeError):
                search()
        self.assertIn('duration_ms=500.000 status=error error_type=RuntimeError', logs.output[0])
        self.assertNotIn('private query content', logs.output[0])
