# frnkstn-search

RabbitMQ Stream ingestion with persistent Tantivy BM25 keyword search and
pgvector semantic search, with hybrid reciprocal rank fusion (RRF). Results
retain original message content and client lookup metadata.
Python 3.11+, `uv`, and PostgreSQL with pgvector are required.

## Setup

```sh
uv sync --locked
cp .env.example .env
# Start local Postgres with pgvector; uses a persistent Docker volume.
docker compose up -d --wait postgres
uv run --env-file .env python -m messaging.consumer
```

Set `DATABASE_URL` to your Postgres connection string and `TANTIVY_INDEX_PATH`
to the local keyword index directory. The application automatically creates the
`vector` extension, `search_documents` table, and cosine HNSW index. For a managed
database, enable pgvector first if the application role cannot create extensions.
The Compose credentials are local development defaults; configure
`POSTGRES_PASSWORD` and the matching `DATABASE_URL` when changing them.

Semantic embeddings run locally using FastEmbed's `BAAI/bge-small-en-v1.5`
(384 dimensions). The first semantic insertion or query downloads the model;
`FASTEMBED_CACHE_PATH` controls its cache. Messages are split into overlapping
chunks before embedding. Model identity is stored
with each vector and queries only match the same model. Changing the model or
vector dimensions requires a schema migration and re-embedding documents.

Configure `.env` for a RabbitMQ broker with the `rabbitmq_stream` plugin enabled
and its native Stream port (5552) reachable. Port 5672 is the separate AMQP
listener. The broker's advertised Stream hostname must also be reachable from
this process. On a local broker, enable the plugin with:

```sh
rabbitmq-plugins enable rabbitmq_stream
```

The consumer creates the configured stream if missing and reads from its first
retained message. SIGINT/SIGTERM close connections and index resources.
Malformed documents are logged by offset and skipped. Connection loss or a
backend failure exits with an error; restart the consumer to replay messages.
Indexing runs in a worker thread so model inference and disk writes do not block
RabbitMQ heartbeats.

The frnkstn publisher should send an AMQP message whose data body is UTF-8 JSON:

```json
{
  "message_type": "channel_message",
  "server_id": "3a3bf253-3d3b-4c32-8b60-bd3bb988cf9f",
  "channel_id": "59ed948a-18ac-4f36-907e-06b620f265ba",
  "message_id": "10000000-e100-11f1-8000-000000000001",
  "author_id": "cfa3ca56-67b5-4075-9696-f0c227c1bdb2",
  "content": "Message text"
}
```

`message_type` selects the routing metadata required to fetch the original
message. DMs use `dm_id`, `message_id`, `author_id`, and `receiver_id`; channel
messages use `server_id`, `channel_id`, `message_id`, and `author_id`. Identifiers
must be UUID strings. Search IDs are derived from the type, container IDs, and
message ID, so repeated deliveries replace the same document in both stores.
Other JSON metadata is retained. See [the corpus contract](data/corpus/README.md)
for both message types and the existing client gRPC lookup requests. Each message
writes pgvector first and then commits Tantivy. The two writes are independent:
a crash between them can temporarily leave different results in each backend.
Replay repairs partial writes. No broker offsets are committed; retain the full
stream history needed for replay, or introduce a durable checkpoint and recovery
strategy before pruning it. Run one ingestion writer per Tantivy directory.

## Chunking and overlap

`SearchIndex` (used by the consumer and full corpus imports) computes one set of
chunks and writes the same boundaries to both backends. Configure the
`ChunkConfig` defaults in `lib/search_utils.py`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `strategy` | `semantic` | `fixed` word windows or embedding-based `semantic` boundaries |
| `max_words` | `160` | Maximum whitespace-delimited words per chunk |
| `overlap_words` | `32` | Words repeated at the start of the next chunk |
| `min_words` | `40` | Minimum size before accepting a semantic boundary |
| `similarity_threshold` | `0.65` | Split at adjacent sentence cosine similarity below this value |

Semantic chunking embeds sentences, detects changes in topic, and prefers
sentence boundaries within the word budget. Long sentences fall back to bounded
word windows. Small messages remain one chunk. Overlap must be less than the
maximum; the minimum must be between 1 and the maximum. The maximum is a word
budget, not a model-token guarantee: unusually long code identifiers or URLs can
still hit the embedding model's token limit.

Each stored chunk has an index, its exact source text, and start/end character
offsets into the original message. Both backends retain the full original
message and its routing metadata. Updating a message replaces all of its chunks
in one backend transaction/commit, including removal of stale trailing chunks;
deleting a message removes all chunks. The stores remain independent, so stream
replay is still needed to repair a crash between backend writes.

The standalone `InvertedIndex` and `SemanticSearch` constructors default to fixed
windows using the shared word/overlap defaults. Pass a `Chunker(ChunkConfig(...))` to
customize them. A keyword-only corpus import uses fixed windows and honors the
word/overlap defaults from `lib/search_utils.py` without loading an embedding
model. Chunking settings are not read from environment variables.

Existing Tantivy records remain readable. PostgreSQL automatically adds
`document_id` and `chunk` columns and treats old rows as whole-message chunks.
Replay the stream or re-import the corpus to chunk existing content. Changes to
chunk settings also require replay/re-import; they do not rechunk stored data at
query time. Back up a deployed database before applying schema changes.

## Message corpus

A starter corpus contains 24 synthetic messages with client lookup metadata for
both DMs and server channels. Validate or import it with:

```sh
uv run python -m lib.corpus data/corpus/messages.jsonl --validate-only
uv run --env-file .env python -m lib.corpus data/corpus/messages.jsonl
```

The fixtures contain synthetic IDs and cannot fetch real messages from your API.
Actual message exports must use their original IDs. See
[data/corpus/README.md](data/corpus/README.md) for the contract, client lookup,
and migration from the old generic ingestion payload.

## Search

In another terminal after ingesting documents:

```sh
uv run --env-file .env python -m lib.search keyword 'rabbitmq stream' --limit 10
uv run --env-file .env python -m lib.search semantic 'how are messages delivered?' --limit 10
uv run --env-file .env python -m lib.search hybrid 'rabbitqm dm' --limit 10 --explain
```

Prepared keyword queries use literal words with OR semantics, using shared
Unicode normalization and `data/stopwords.txt`. Tantivy uses its built-in BM25
ranking. Changes to tokenization or stopwords require rebuilding the keyword
index. The CLI opens Tantivy without a writer lock, so it can search while the
consumer runs. Scores from keyword and semantic search use different scales.
Semantic scores are cosine similarity; HNSW provides approximate nearest neighbors.
Both backends rank a message by its best chunk and deduplicate before applying
the message limit. An exact SQL fallback fills underfilled semantic results when
model filtering or repeated chunks exhaust approximate candidates.

Hybrid retrieval obtains up to `--candidate-limit` messages from each backend
(default 50, increased to at least `--limit`) and fuses their ranks:

```text
score(message) = keyword_weight / (rrf_k + keyword_rank)
               + semantic_weight / (rrf_k + semantic_rank)
```

Ranks start at 1. A missing backend match contributes zero. Defaults are
`--rrf-k 60`, `--keyword-weight 1`, and `--semantic-weight 1`; a zero weight
disables that branch. Each message gets at most one vote per backend, regardless
of chunk count. Ties use the message ID for stable ordering. Hybrid `score` is an
RRF score, not a probability or cosine similarity. Results include
`matched_chunk` and `retrieval` evidence with each backend's rank, raw score, and
best chunk. Direct backend `.search()` preserves its earlier document-plus-score
shape; pass `include_chunks=True` for chunk details.

### Spell correction and query rewriting

The CLI and `SearchIndex.search()` use one OpenRouter free-model request for
spelling correction, keyword rewriting, semantic query rewriting, and expansion.
Set `OPENROUTER_API_KEY` in `.env`. Non-secret settings are in
`QueryEnhancementConfig` in `lib/search_utils.py`:

| Setting | Default |
| --- | --- |
| `model` | `openrouter/free` |
| `timeout_seconds` | `45` |
| `max_tokens` | `4096` |

The default [OpenRouter free router](https://openrouter.ai/docs/guides/routing/routers/free-router)
selects an available free model supporting the requested structured JSON output.
A specific model can be configured only with a `:free` model ID; paid models and
paid fallback lists are not used. The resolved model is included in the query
plan. Only the query and enhancement flags are sent to OpenRouter; messages,
message metadata, and index vocabulary stay local.

Responses are validated before retrieval. Original lexical terms are retained
alongside model corrections and expansions. The model is instructed to preserve
intent, negation, names, literals, identifiers, and dates. There is no manual
spelling algorithm or alias dictionary. If the API key is missing, the provider
fails, or the response is invalid, retrieval uses the original query and exposes
`query.enhancement.status = "unavailable"` with a sanitized error. A successful
response uses `status = "applied"`. This makes failures visible in comparisons.

Use `--no-spell-correction` or `--no-rewrite` to disable either step. Disabling
both, an empty query, or a zero result limit makes no enhancement request. Raw
backend `.search()` methods do no query enhancement. `--explain` includes the
original/corrected queries, keyword and semantic forms, expansions, corrections,
and model/status metadata.

### Search duration logging

The CLI logs enhancement, keyword retrieval, semantic retrieval, RRF, and total
search durations to stderr, in milliseconds using a monotonic clock. Failures
also log duration and exception type. Timing logs omit query text, message
content, API keys, and raw provider responses.

CLI stdout is a JSON object containing `duration_ms` and `results`; `--explain`
also includes `query`. Total duration covers enhancement and retrieval, including
lazy embedding-model loading, but excludes argument parsing, database/index
opening, and output serialization. The Python `SearchIndex.search()` API retains
its list return by default; `explain=True` adds the timed response envelope.
Direct backend calls retain their existing result shapes and emit timing logs.
Configure application logging at INFO level to see those logs outside the CLI.

Python usage:

```python
from lib.inverted_index import InvertedIndex
from lib.semantic_search import SemanticSearch
from lib.search import SearchIndex
from lib.corpus import client_fetch, read_corpus

with InvertedIndex("data/tantivy") as keyword, SemanticSearch() as semantic:
    index = SearchIndex(keyword, semantic)
    document = read_corpus("data/corpus/messages.jsonl")[0]
    index.add_document(document)
    hit = keyword.search("rabbitmq")[0]
    print(client_fetch(hit))  # Authenticated client uses this RPC and request.
    print(index.search("message delivery", mode="hybrid", explain=True))
    index.remove_document(document["id"])
```

The Python example requires `DATABASE_URL` in the environment. Deletion is
available through Python; the stream contract currently represents upserts only.
A deletion is not retained as a stream tombstone and replay can restore it.
Search performs no permission filtering; an app-facing retrieval service must
enforce access using the retained metadata. This setup does not include an HTTP
API or answer generation.

## Checks

```sh
uv run python -m unittest discover -s tests -v
# Use a disposable pgvector database to also run real SQL integration tests:
TEST_DATABASE_URL=postgresql://frnkstn:frnkstn@localhost:5432/frnkstn \
  uv run python -m unittest discover -s tests -v
```

Integration tests use deterministic embeddings to check SQL cosine ranking,
metadata, replacement, persistence, deletion, and model isolation without model
downloads. Corpus tests also verify that both message types retain client lookup metadata
after replay and retrieval. Tests needing Postgres are skipped without
`TEST_DATABASE_URL`. Chunking, OpenRouter response-validation, timing, and RRF tests run without downloads;
additional SQL integration tests cover shared boundaries, shrink/delete behavior,
legacy-schema migration, and client lookup metadata after hybrid fusion.
