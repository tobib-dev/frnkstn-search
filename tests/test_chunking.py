import json
import tempfile

import tantivy
import unittest

from lib.search_utils import ChunkConfig
from lib.chunking import Chunker, validate_chunks
from lib.inverted_index import InvertedIndex


class ChunkingTests(unittest.TestCase):
    def test_fixed_overlap_offsets_and_full_coverage(self):
        text = '  café\nzero one two three four five six seven eight nine  '
        chunker = Chunker(ChunkConfig(strategy='fixed', max_words=5, overlap_words=2, min_words=2))
        chunks = chunker.split(text)
        validate_chunks(text, chunks)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, len(text))
        for before, after in zip(chunks, chunks[1:]):
            self.assertEqual(before.text.split()[-2:], after.text.split()[:2])
        self.assertTrue(all(len(chunk.text.split()) <= 5 for chunk in chunks))

    def test_semantic_boundaries_respond_to_embedding_changes(self):
        text = 'Cats like naps. Cats chase mice. Trucks haul sand. Trucks carry rocks.'
        config = ChunkConfig(strategy='semantic', max_words=12, overlap_words=1,
                             min_words=4, similarity_threshold=0.5)
        calls = []

        def embed(sentence):
            calls.append(sentence)
            return [1, 0] if 'Cats' in sentence else [0, 1]

        chunks = Chunker(config).split(text, embed=embed)
        validate_chunks(text, chunks)
        self.assertEqual(len(calls), 4)
        self.assertEqual(chunks[0].text, 'Cats like naps. Cats chase mice.')
        self.assertEqual(chunks[1].text, 'mice. Trucks haul sand. Trucks carry rocks.')
        # With no topic change there is no need to split this bounded message.
        together = Chunker(config).split(text, embed=lambda _: [1, 0])
        self.assertEqual(len(together), 1)

    def test_long_sentence_and_empty_input(self):
        config = ChunkConfig(strategy='semantic', max_words=5, overlap_words=0, min_words=2)
        text = ' '.join(str(i) for i in range(37))
        chunks = Chunker(config).split(text)
        validate_chunks(text, chunks)
        self.assertEqual(' '.join(chunk.text for chunk in chunks), text)
        self.assertTrue(all(len(chunk.text.split()) <= 5 for chunk in chunks))
        self.assertEqual(Chunker(config).split('')[0].text, '')
        self.assertEqual(Chunker(config).split('   ')[0].text, '   ')

    def test_invalid_settings_and_embeddings_fail_explicitly(self):
        for changes in ({'overlap_words': 160}, {'max_words': 0}, {'min_words': 0},
                        {'strategy': 'unknown'}, {'similarity_threshold': float('nan')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ChunkConfig(**changes)
        chunker = Chunker(ChunkConfig(max_words=8, overlap_words=1, min_words=2))
        with self.assertRaises(ValueError):
            chunker.split('First sentence. Second sentence.')
        with self.assertRaises(RuntimeError):
            chunker.split('First sentence. Second sentence.', embed=lambda _: [0, 0])

    def test_keyword_chunks_persist_replace_and_delete_as_one_message(self):
        chunker = Chunker(ChunkConfig(strategy='fixed', max_words=4, overlap_words=1, min_words=2))
        with tempfile.TemporaryDirectory() as directory:
            with InvertedIndex(directory, chunker=chunker) as index:
                index.add_document({'id': 'a', 'content': 'needle alpha beta gamma ' * 24, 'author': 'kept'})
                index.add_document({'id': 'b', 'content': 'needle compact'})
                matches = index.search('needle', 2, include_chunks=True)
                self.assertEqual({hit['id'] for hit in matches}, {'a', 'b'})
                hit = next(hit for hit in matches if hit['id'] == 'a')
                self.assertEqual(hit['author'], 'kept')
                self.assertLessEqual(len(hit['matched_chunk']['text'].split()), 4)
            with InvertedIndex(directory, chunker=chunker) as index:
                self.assertEqual(len(index.search('needle', 2)), 2)
                index.add_document({'id': 'a', 'content': 'replacement'})
                self.assertEqual([hit['id'] for hit in index.search('alpha')], [])
                self.assertEqual([hit['id'] for hit in index.search('needle')], ['b'])
                self.assertTrue(index.remove_document('a'))
                self.assertFalse(index.remove_document('a'))
                self.assertEqual(index.search('replacement'), [])


class LegacyKeywordTests(unittest.TestCase):
    def test_old_stored_message_remains_readable_and_can_be_replaced(self):
        document = {'id': 'legacy', 'content': 'original message', 'author': 'retained'}
        with tempfile.TemporaryDirectory() as directory:
            with InvertedIndex(directory) as index:
                entry = tantivy.Document(id=document['id'], content=document['content'])
                entry.add_bytes('document', json.dumps(document).encode())
                index.writer.add_document(entry)
                index.writer.commit()
            with InvertedIndex(directory) as index:
                stored = index.search('original')[0]
                stored.pop('score')
                self.assertEqual(stored, document)
                hit = index.search('original', include_chunks=True)[0]
                self.assertEqual(hit['matched_chunk']['text'], document['content'])
                index.add_document(dict(document, content='replacement message'))
                self.assertEqual(index.search('original'), [])
                self.assertEqual(index.search('replacement')[0]['author'], 'retained')
