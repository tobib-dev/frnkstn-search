"""Run against a disposable TEST_DATABASE_URL; each test owns an isolated schema."""

import os
import tempfile
import unittest
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4
from unittest.mock import Mock

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from lib.chunking import Chunker
from lib.corpus import client_fetch, normalize_message, read_corpus
from lib.inverted_index import InvertedIndex
from lib.search import SearchIndex
from lib.query import QueryPlan, QueryProcessor
from lib.phases import SearchPhases, SearchPhaseTimeout
from lib.semantic_search import SemanticSearch
from lib.search_utils import (
    ChunkConfig,
    DIMENSIONS,
    SEARCH_PHASES,
    SearchOptions,
    SearchTimeoutConfig,
)


class TopicEmbeddings:
    model_name = 'topic-fixture'

    def document(self, text):
        if 'broken' in text:
            raise RuntimeError('embedding failed')
        result = np.zeros(DIMENSIONS, dtype=np.float32)
        result[0 if 'cat' in text.lower() else 1] = 1
        return result

    query = document


@unittest.skipUnless(os.environ.get('TEST_DATABASE_URL'), 'requires TEST_DATABASE_URL')
class SearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.admin = psycopg.connect(os.environ['TEST_DATABASE_URL'], autocommit=True)
        self.addCleanup(self.admin.close)
        self.admin.execute('CREATE EXTENSION IF NOT EXISTS vector')
        self.schema = 'chunk_test_' + uuid4().hex
        self.admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addCleanup(lambda: self.admin.execute(
            sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema))
        ))
        self.url = make_conninfo(os.environ['TEST_DATABASE_URL'], options=f'-csearch_path={self.schema},public')

    def test_shared_chunks_hybrid_lookup_replacement_and_failure_rollback(self):
        chunker = Chunker(ChunkConfig(max_words=8, overlap_words=2, min_words=4, similarity_threshold=0.5))
        corpus = read_corpus(Path(__file__).resolve().parents[1] / 'data/corpus/messages.jsonl')
        first, second = corpus[0].copy(), corpus[-1].copy()
        first['content'] = 'A cat sleeps peacefully. A cat enjoys naps. Database transactions commit changes. Vector storage persists messages.'
        second['content'] = 'The truck carries message deliveries.'
        for document in (first, second):
            document.pop('id')
            document['message_id'] = str(uuid4())
        first, second = normalize_message(first), normalize_message(second)
        with tempfile.TemporaryDirectory() as directory, InvertedIndex(directory) as keyword, \
                SemanticSearch(self.url, embedder=TopicEmbeddings()) as semantic:
            processor = Mock(spec=QueryProcessor)
            processor.prepare.return_value = QueryPlan(
                'mesages dm', 'messages dm', 'mesages dm messages direct', 'messages dm direct message',
                {'mesages': 'messages'}, ['direct message'],
            )
            index = SearchIndex(keyword, semantic, chunker=chunker, processor=processor)
            for document in (first, second):
                index.add_document(document)
                index.add_document(document)
            rows = semantic.connection.execute(
                'SELECT chunk FROM search_documents WHERE document_id = %s ORDER BY id', (first['id'],)
            ).fetchall()
            self.assertGreater(len(rows), 1)
            self.assertTrue(all(len(row[0]['text'].split()) <= 8 for row in rows))
            response = index.search('mesages dm', SearchOptions(limit=2, explain=True))
            self.assertEqual(response['query']['corrections'], {'mesages': 'messages'})
            self.assertEqual(response['query']['expansions'], ['direct message'])
            self.assertEqual({hit['id'] for hit in response['results']}, {first['id'], second['id']})
            for hit in response['results']:
                original = first if hit['id'] == first['id'] else second
                self.assertEqual(client_fetch(hit), client_fetch(original))
                self.assertEqual(hit['content'], original['content'])
                chunk = hit['matched_chunk']
                self.assertEqual(chunk['text'], original['content'][chunk['start']:chunk['end']])
                self.assertIn('semantic', hit['retrieval'])
            first['content'] = 'A cat.'
            index.add_document(first)
            self.assertEqual(keyword.search('transactions'), [])
            self.assertEqual(semantic.connection.execute(
                'SELECT count(*) FROM search_documents WHERE document_id = %s', (first['id'],)
            ).fetchone()[0], 1)
            with self.assertRaisesRegex(RuntimeError, 'embedding failed'):
                index.add_document(dict(first, content='broken'))
            self.assertEqual(keyword.search('cat')[0]['content'], 'A cat.')
            self.assertEqual(semantic.search('cat', 1)[0]['content'], 'A cat.')
            self.assertTrue(index.remove_document(first['id']))
            self.assertFalse(index.remove_document(first['id']))
            self.assertEqual(keyword.search('cat'), [])
            self.assertNotIn(first['id'], [hit['id'] for hit in semantic.search('cat')])

    def test_old_sql_schema_migrates_and_replay_removes_legacy_row(self):
        with psycopg.connect(self.url, autocommit=True) as connection:
            register_vector(connection)
            connection.execute(f'''CREATE TABLE search_documents (
                id text PRIMARY KEY, document jsonb NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL, model text NOT NULL
            )''')
            connection.execute('INSERT INTO search_documents VALUES (%s, %s, %s, %s)', (
                'legacy', Jsonb({'id': 'legacy', 'content': 'cat', 'metadata': 'preserved'}),
                TopicEmbeddings().document('cat'), TopicEmbeddings.model_name,
            ))
        with SemanticSearch(self.url, embedder=TopicEmbeddings()) as semantic:
            result = semantic.search('cat', 1, include_chunks=True)[0]
            self.assertEqual(result['id'], 'legacy')
            self.assertEqual(result['metadata'], 'preserved')
            self.assertEqual(result['matched_chunk']['text'], 'cat')
            semantic.add_document({'id': 'legacy', 'content': 'truck'})
            self.assertEqual(semantic.connection.execute('SELECT count(*) FROM search_documents').fetchone()[0], 1)
            self.assertEqual(semantic.search('truck', 1)[0]['content'], 'truck')
        with SemanticSearch(self.url, embedder=TopicEmbeddings()) as reopened:
            self.assertEqual(reopened.search('truck')[0]['content'], 'truck')
            self.assertTrue(reopened.remove_document('legacy'))

    def test_many_matching_chunks_do_not_starve_other_messages(self):
        chunker = Chunker(ChunkConfig(strategy='fixed', max_words=4, overlap_words=1, min_words=2))
        with SemanticSearch(self.url, embedder=TopicEmbeddings(), chunker=chunker) as semantic:
            semantic.add_document({'id': 'many', 'content': 'cat one two three ' * 50})
            semantic.add_document({'id': 'other', 'content': 'truck'})
            result = semantic.search('cat', 2, include_chunks=True)
            self.assertEqual({hit['id'] for hit in result}, {'many', 'other'})


    def test_model_filtering_does_not_exhaust_approximate_candidates(self):
        embedder = TopicEmbeddings()
        embedder.model_name = 'noise-model'
        with SemanticSearch(self.url, embedder=embedder) as semantic:
            for i in range(100):
                semantic.add_document({'id': f'noise-{i}', 'content': 'cat'})
            embedder.model_name = 'target-model'
            for i in range(2):
                semantic.add_document({'id': f'target-{i}', 'content': 'truck'})
            # Prefer HNSW even for this small fixture. The best approximate
            # neighbors belong to another model and must not hide target rows.
            semantic.connection.execute('SET enable_seqscan = off')
            results = semantic.search('cat', 2)
            self.assertEqual({hit['id'] for hit in results}, {'target-0', 'target-1'})


    def test_retrieval_budget_cancels_sql_in_a_worker_thread_and_connection_recovers(self):
        with SemanticSearch(self.url, embedder=TopicEmbeddings()) as semantic:
            def slow_query():
                phases = SearchPhases(SearchTimeoutConfig(retrieval_seconds=0.05))
                with phases.phase("retrieval"):
                    with semantic.connection.transaction():
                        semantic._retrieval_execute("SELECT pg_sleep(%s)", (0.5,))
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaises(SearchPhaseTimeout) as caught:
                    pool.submit(slow_query).result()
            self.assertEqual(caught.exception.phase, "retrieval")
            self.assertLess(time.perf_counter() - started, 0.4)
            self.assertEqual(semantic.connection.execute("SELECT 1").fetchone()[0], 1)


    def test_end_to_end_deadline_also_caps_native_sql_timeout(self):
        with SemanticSearch(self.url, embedder=TopicEmbeddings()) as semantic:
            config = SearchTimeoutConfig(end_to_end_seconds=0.05, **{
                f"{phase}_seconds": None for phase in SEARCH_PHASES
            })
            def slow_query():
                phases = SearchPhases(config)
                with phases.search(), phases.phase("retrieval"):
                    with semantic.connection.transaction():
                        semantic._retrieval_execute("SELECT pg_sleep(%s)", (0.5,))
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaises(SearchPhaseTimeout) as caught:
                    pool.submit(slow_query).result()
            self.assertEqual(caught.exception.phase, "end_to_end")
            self.assertEqual(semantic.connection.execute("SELECT 1").fetchone()[0], 1)
