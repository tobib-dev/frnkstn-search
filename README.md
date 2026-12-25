# frnkstn-search

RabbitMQ Stream ingestion with persistent Tantivy BM25 keyword search and
pgvector semantic search. Both return original document metadata plus `score`.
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
`FASTEMBED_CACHE_PATH` controls its cache. Text is embedded as one document and
long inputs are truncated to the model's token limit. Model identity is stored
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
```

Keyword queries treat input as literal words with OR semantics, using shared
Unicode normalization and `data/stopwords.txt`. Tantivy uses its built-in BM25
ranking. Changes to tokenization or stopwords require rebuilding the keyword
index. The CLI opens Tantivy without a writer lock, so it can search while the
consumer runs. Scores from keyword and semantic search use different scales.
Semantic scores are cosine similarity; HNSW provides approximate nearest neighbors.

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
    print(semantic.search("message delivery"))
    index.remove_document(document["id"])
```

The Python example requires `DATABASE_URL` in the environment. Deletion is
available through Python; the stream contract currently represents upserts only.
A deletion is not retained as a stream tombstone and replay can restore it.
Search performs no permission filtering; an app-facing retrieval service must
enforce access using the retained metadata. This setup does not include an HTTP
API, hybrid score fusion, or LLM generation.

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
`TEST_DATABASE_URL`.
