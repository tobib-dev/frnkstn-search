import unittest
from dataclasses import FrozenInstanceError, replace

from lib.search_utils import (
    BatchSearchOptions, EnhancementMethod, EvaluationOptions, RerankMethod,
    RRFOptions, SearchMethod, SearchOptions,
)


class SearchOptionsTests(unittest.TestCase):
    def test_methods_are_explicit_and_optional(self):
        options = SearchOptions(method='semantic', enhancement='none', rerank='cross_encoder')
        self.assertIs(options.method, SearchMethod.SEMANTIC)
        self.assertIsNone(options.enhancement)
        self.assertIs(options.rerank, RerankMethod.CROSS_ENCODER)
        self.assertTrue(options.uses_semantic)
        self.assertFalse(options.uses_keyword)
        self.assertEqual(options.candidate_depth, 50)
        self.assertEqual(replace(options, limit=0).candidate_depth, 0)
        with self.assertRaises(FrozenInstanceError):
            options.limit = 20

    def test_invalid_methods_and_configurations_fail_before_search(self):
        for fields in ({'method': 'unknown'}, {'enhancement': 'manual'}, {'rerank': 'magic'},
                       {'candidate_limit': 0}, {'limit': -1}, {'explain': 1},
                       {'fusion': RRFOptions(keyword_weight=0, semantic_weight=0)}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                SearchOptions(**fields)
        with self.assertRaises(ValueError):
            BatchSearchOptions(batch_size=0)
        with self.assertRaises(ValueError):
            EvaluationOptions(cutoffs=(0,))
        self.assertIsNone(EvaluationOptions().search.enhancement)

    def test_method_selection_controls_individual_enhancement_features(self):
        self.assertTrue(EnhancementMethod.OPENROUTER.corrects_spelling)
        self.assertTrue(EnhancementMethod.OPENROUTER.rewrites_query)
        self.assertFalse(EnhancementMethod.SPELL_CORRECTION.rewrites_query)
        self.assertFalse(EnhancementMethod.QUERY_REWRITE.corrects_spelling)
        self.assertIsNone(EnhancementMethod.from_flags(correct=False, rewrite=False))
        options = SearchOptions(fusion=RRFOptions(keyword_weight=0))
        self.assertFalse(options.uses_keyword)
        self.assertTrue(options.uses_semantic)
