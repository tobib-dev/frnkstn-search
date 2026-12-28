import unittest
from unittest.mock import Mock

from lib.reranking import CrossEncoderReranker
from lib.search_utils import RerankConfig


def hit(document_id, text, score=0.02):
    return {'id': document_id, 'content': text, 'score': score, 'channel_id': 'retained'}


class RerankingTests(unittest.TestCase):
    def test_cross_encoder_changes_order_and_preserves_retrieval_evidence(self):
        encoder = Mock()
        encoder.rerank_pairs.return_value = [0.1, 0.9]
        reranker = CrossEncoderReranker(encoder=encoder)
        original = [dict(hit('a', 'unrelated', 0.04), retrieval={'keyword': {'rank': 1, 'score': 10}}),
                    dict(hit('b', 'relevant', 0.02), retrieval={'semantic': {'rank': 1, 'score': 0.8}})]
        result = reranker.rerank('query', original, limit=1)
        self.assertEqual(result[0]['id'], 'b')
        self.assertEqual(result[0]['score'], 0.9)
        self.assertEqual(result[0]['rerank_score'], 0.9)
        self.assertEqual(result[0]['retrieval_score'], 0.02)
        self.assertEqual(result[0]['rrf_score'], 0.02)
        self.assertEqual(result[0]['channel_id'], 'retained')
        self.assertEqual(result[0]['retrieval'], original[1]['retrieval'])
        self.assertEqual(original[1]['score'], 0.02)

    def test_inference_batches_query_passage_pairs_across_queries(self):
        encoder = Mock()
        encoder.rerank_pairs.return_value = [0.1, 0.9, 0.7]
        reranker = CrossEncoderReranker(RerankConfig(batch_size=2), encoder=encoder)
        result = reranker.rerank_batch([
            ('first', [hit('a', 'alpha'), hit('b', 'beta')]),
            ('second', [hit('c', 'gamma')]), ('empty', []),
        ], limit=1)
        self.assertEqual([[item['id'] for item in group] for group in result], [['b'], ['c'], []])
        encoder.rerank_pairs.assert_called_once_with(
            [('first', 'alpha'), ('first', 'beta'), ('second', 'gamma')], batch_size=2,
        )

    def test_best_matched_passage_is_scored_instead_of_truncating_the_message_front(self):
        encoder = Mock()
        encoder.rerank_pairs.return_value = [0.9, 0.1]
        reranker = CrossEncoderReranker(encoder=encoder)
        document = hit('a', 'irrelevant opening. important tail.')
        document['matched_chunk'] = {'text': 'important tail.'}
        document['retrieval'] = {'keyword': {'chunk': {'text': 'important tail.'}},
                                 'semantic': {'chunk': {'text': 'irrelevant opening.'}}}
        result = reranker.rerank('important', [document, document], limit=2)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['rerank']['passage'], 'important tail.')
        self.assertEqual(result[0]['content'], document['content'])
        self.assertEqual(len(encoder.rerank_pairs.call_args.args[0]), 2)

    def test_fallback_passages_are_bounded(self):
        config = RerankConfig(passage_max_words=4, passage_overlap_words=1, max_passages_per_message=2)
        encoder = Mock()
        encoder.rerank_pairs.return_value = [0.2, 0.3]
        reranker = CrossEncoderReranker(config, encoder=encoder)
        reranker.rerank('query', [hit('a', ' '.join(str(i) for i in range(40)))], limit=1)
        pairs = encoder.rerank_pairs.call_args.args[0]
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(len(text.split()) <= 4 for _, text in pairs))

    def test_empty_and_zero_limit_do_not_load_the_model(self):
        encoder = Mock()
        reranker = CrossEncoderReranker(encoder=encoder)
        self.assertEqual(reranker.rerank('query', [], limit=1), [])
        self.assertEqual(reranker.rerank('query', [hit('a', 'text')], limit=0), [])
        self.assertEqual(reranker.rerank_batch([], limit=2), [])
        encoder.rerank_pairs.assert_not_called()

    def test_invalid_model_scores_fail_explicitly(self):
        for scores in ([], [float('nan')], [float('inf')], [1, 2]):
            encoder = Mock()
            encoder.rerank_pairs.return_value = scores
            with self.subTest(scores=scores), self.assertRaises(RuntimeError):
                CrossEncoderReranker(encoder=encoder).rerank('query', [hit('a', 'text')], limit=1)
        for changes in ({'batch_size': 0}, {'model': ''}, {'max_passages_per_message': 0},
                        {'passage_overlap_words': 160}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                RerankConfig(**changes)
