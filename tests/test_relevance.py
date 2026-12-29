import json
import unittest
from unittest.mock import Mock, patch

import httpx

from lib.evaluation import EvaluationCase, compare_evaluation, run_evaluation
from lib.openrouter import OpenRouterError
from lib.relevance import RelevanceJudge
from lib.search_utils import EvaluationOptions, RelevanceJudgeConfig


class RelevanceTests(unittest.TestCase):
    def judge(self, transform=lambda items: items, batch_size=8):
        requests = []
        def respond(request):
            payload = json.loads(request.content)
            data = json.loads(payload["messages"][1]["content"])
            requests.append(data)
            items = [{"id": doc["id"], "grade": 3, "explanation": "Database information"}
                     for doc in data["documents"]]
            return httpx.Response(200, json={"model": "test/model:free", "choices": [
                {"message": {"content": json.dumps({"judgments": transform(items)})}}]})
        return RelevanceJudge(config=RelevanceJudgeConfig(batch_size=batch_size), api_key="fake",
                              transport=httpx.MockTransport(respond)), requests

    def test_rank_blind_batching_complete_coverage_and_model_reporting(self):
        judge, requests = self.judge(batch_size=2)
        report = judge.judge("db", {"c": "C", "a": "A", "b": "B"})
        self.assertEqual(len(requests), 2)
        self.assertEqual(set(report["judgments"]), {"a", "b", "c"})
        self.assertEqual(report["pool_size"], 3)
        self.assertEqual(report["models"], ["test/model:free"])
        self.assertEqual(len(report["phases"]), 2)
        self.assertGreaterEqual(report["duration_ms"], 0)
        self.assertEqual(requests[0], {"query": "db", "documents": [
            {"id": "doc-0", "content": "A"}, {"id": "doc-1", "content": "B"}]})

    def test_missing_duplicate_unexpected_and_invalid_grades_fail(self):
        transforms = [lambda items: [], lambda items: items + items,
                      lambda items: [dict(items[0], id="unknown")],
                      lambda items: [dict(items[0], grade=True)],
                      lambda items: [dict(items[0], grade=4)],
                      lambda items: [dict(items[0], explanation="")]]
        for transform in transforms:
            with self.subTest(transform=transform), self.assertRaises(OpenRouterError):
                self.judge(transform)[0].judge("db", {"a": "database"})

    def test_provider_failure_propagates_without_body_or_secret(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(429, text="private body"))
        with self.assertRaisesRegex(OpenRouterError, "^OpenRouter returned HTTP 429$"):
            RelevanceJudge(api_key="secret", transport=transport).judge("db", {"a": "data"})

    @patch("lib.evaluation.read_corpus")
    @patch("lib.evaluation.RelevanceJudge")
    def test_pipeline_uses_whole_pool_and_original_query(self, constructor, corpus):
        corpus.return_value = [{"id": "a", "content": "old"}, {"id": "b", "content": "unretrieved"}]
        constructor.return_value.judge.return_value = {
            "judgments": {"a": {"grade": 3}, "b": {"grade": 2}, "c": {"grade": 0}},
            "duration_ms": 5}
        index = Mock()
        index.search_batch.return_value = {"duration_ms": 2, "results": [{
            "query": {"original": "db", "semantic": "database rewritten"}, "duration_ms": 2,
            "results": [{"id": "a", "content": "current"}, {"id": "c", "content": "other"}]}]}
        report = run_evaluation(index, [EvaluationCase("q", "db", {})], EvaluationOptions(cutoffs=(1,)))
        constructor.return_value.judge.assert_called_once_with("db", {
            "a": "current", "b": "unretrieved", "c": "other"})
        self.assertAlmostEqual(report["metrics"]["f1@1"], 2/3)
        self.assertEqual(report["metrics"]["recall@1"], 0.5)
        self.assertEqual(report["judging_duration_ms"], 5)
        constructor.return_value.judge.reset_mock()
        compared = compare_evaluation(index, [EvaluationCase("q", "db", {})], EvaluationOptions(cutoffs=(1,)))
        constructor.return_value.judge.assert_called_once()
        self.assertEqual(compared["metric_delta"]["f1@1"], 0)
