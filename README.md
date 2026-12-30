# frnkstn-search

RabbitMQ Stream ingestion with persistent Tantivy BM25 keyword search and
pgvector semantic search, with hybrid reciprocal rank fusion (RRF). Results
retain original message content and client lookup metadata. OpenRouter free models
generate cited answers and summaries from retrieved messages.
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

### Python method selection

Search methods and their options are declared in `lib/search_utils.py`. The public
API uses one optional options argument instead of separate retrieval, enhancement,
reranking, and fusion keyword arguments:

```python
from lib.search_utils import (
    BatchSearchOptions, EnhancementMethod, RerankMethod, SearchMethod, SearchOptions,
)

options = SearchOptions(
    method=SearchMethod.HYBRID,
    enhancement=EnhancementMethod.OPENROUTER,
    rerank=RerankMethod.CROSS_ENCODER,
    limit=10,
    explain=True,
)
result = index.search("db", options)
batch = index.search_batch(["db", "message delivery"], BatchSearchOptions(options, batch_size=8))
```

| Option | Methods |
| --- | --- |
| `method` | `SearchMethod.KEYWORD`, `SEMANTIC`, or `HYBRID` |
| `enhancement` | `None`, `EnhancementMethod.OPENROUTER` (both features), `SPELL_CORRECTION`, or `QUERY_REWRITE` |
| `rerank` | `None` or `RerankMethod.CROSS_ENCODER` |

`None` disables the optional enhancement or reranking step. All enhancement
methods use the configured OpenRouter free model. `SearchOptions()` preserves
the defaults: hybrid retrieval, both enhancement features, and no reranking.
Limits and candidate depth live in `SearchOptions`; RRF parameters live in its
`fusion=RRFOptions(...)` field. These frozen options are validated at construction;
use `dataclasses.replace` to derive another configuration.

`QueryProcessor.prepare(query, method=...)` uses the same enhancement selector.
`run_evaluation(index, cases, options=None)` accepts `EvaluationOptions`, which
groups search options, evaluation cutoffs, and batch size; its default disables
enhancement. Batch search always returns timed query envelopes. Single search
returns a list unless `SearchOptions.explain=True`.

The existing CLI flags remain available. Explicit method selectors can also be
used: `--enhancement-method none|openrouter|spell_correction|query_rewrite` and
`--rerank-method none|cross_encoder`. Use either these selectors or the equivalent
legacy flags for each feature. Python callers should migrate old per-call keyword
arguments to the options classes.

### Search-cycle timeouts

`SearchTimeoutConfig` in `lib/search_utils.py` sets a **45-second end-to-end
search deadline** alongside the individual stage budgets. Each stage starts a
fresh stage allowance, capped by the remaining end-to-end budget. The total
budget covers the full `search()` or `search_batch()` call, including query
enhancement, embedding, retrieval, fusion, reranking, and waits within a batch.
Nested searches in a batch share its deadline instead of restarting it.

| Setting | Default | Covers |
| --- | --- | --- |
| `end_to_end_seconds` | `45` | Entire search or batch call |
| `llm_generation_seconds` | `20` | OpenRouter query enhancement, including response validation |
| `embedding_seconds` | `5` | Query vector generation and lazy embedding-model loading |
| `retrieval_seconds` | `5` | Keyword and vector retrieval together, deduplication, and exact fallback |
| `fusion_seconds` | `1` | RRF ranking fusion |
| `reranking_seconds` | `14` | Candidate preparation, cross-encoder loading, and inference |

The default stage allocations add up to exactly **45 seconds**. Configuration
rejects finite stage allocations whose sum exceeds the end-to-end timeout. The
overall deadline also bounds batch waits, repeated queries, and pipeline overhead.

Set a field to `None` to disable that budget (the overall deadline still applies),
or pass a custom
`SearchTimeoutConfig` as `SearchIndex(..., timeouts=config)`. Standalone
`SemanticSearch.search()` also separates embedding and retrieval; its constructor
accepts the same timeout configuration. Ingestion is unaffected. The current LLM
stage generates query enhancements; the project does not generate answers.

A generation-stage timeout preserves the original query and records
`query.enhancement.status = "timed_out"` only while the total budget remains.
Expiration of the end-to-end deadline raises `SearchPhaseTimeout` with
`phase = "end_to_end"`; it never falls back into additional retrieval work.
Embedding, retrieval, fusion, or
reranking timeouts raise `SearchPhaseTimeout`, including its phase, budget, and
elapsed duration. The CLI exits nonzero with a structured error. Required-stage
timeouts do not return incomplete or falsely reranked results.

Timed response envelopes include `end_to_end_timeout_seconds` and a `phases`
array with each executed stage's budget, duration, and status. Batch queries receive independent search-stage
budgets; each shared reranking group gets a fresh reranking budget and records
`scope = "batch"` on its phase event.

Deadline checks run around backend operations and between inference results.
On POSIX main-thread searches, interval timers also interrupt blocking Python/IO
work, while preserving existing active timers. On worker threads or platforms
without those timers, checks are cooperative. Native model calls and Tantivy
searches cannot be forcibly interrupted mid-call and can exceed their budget
until control returns to Python. PostgreSQL queries use the remaining retrieval
budget as `statement_timeout`, so SQL is cancelled server-side even in worker
threads. HTTP waits are capped by the remaining generation budget in addition
to the transport inactivity limits below. Model loading and cleanup can affect
when a timeout is delivered.

### Cross-encoder reranking and batch search

Use `--rerank` to rerank the candidate pool before applying `--limit`:

```sh
uv run --env-file .env python -m lib.search hybrid 'database storage' --rerank --explain
uv run --env-file .env python -m lib.search hybrid --batch-file data/eval/queries.jsonl --rerank --batch-size 8 --explain
```

The local cross-encoder is `Xenova/ms-marco-MiniLM-L-6-v2`, loaded lazily through
FastEmbed. Its first use downloads the model into `FASTEMBED_CACHE_PATH`.
`RerankConfig` in `lib/search_utils.py` controls the model, inference batch size
(default 32), maximum passages per message (3), and passage sizes (160 words with
32-word overlap). Configuration and shared constants are imported from that
module. Reranking is enabled explicitly so existing searches retain their scores
and startup behavior.

`--candidate-limit` controls how many messages are considered (default 50,
increased to at least the final limit). For hybrid search this pool is ordered
by RRF first; keyword and semantic modes use their respective scores. The
cross-encoder scores query/passage pairs from the best matched chunks, using
bounded source windows when no chunk evidence is available. A message's best
passage score determines its final order. Original message content, client lookup
identifiers, and retrieval evidence remain in the result. Final `score` and
`rerank_score` are raw cross-encoder logits, not probabilities. `retrieval_score`
retains the earlier score, and hybrid results also expose `rrf_score`.

A batch file is JSONL containing query strings or objects with `id` and `query`.
IDs must be unique; omitted IDs use the line number. `SearchIndex.search_batch()`
returns timed query envelopes in input order, including empty results and
repeated queries. Retrieval reuses the backend/model instances; cross-encoder
pairs from multiple queries are combined into inference batches. `--batch-size`
controls how many queries are grouped, independently of the model's inference
batch size. A reranking failure is surfaced rather than returning unmarked
retrieval-only results.

The batch response's `duration_ms` is total elapsed time. Each query has its own
`duration_ms`; with reranking this includes waiting for later queries in its
group before the shared inference completes. `retrieval_duration_ms` isolates
retrieval, and `rerank_batch_duration_ms` reports that group's shared inference
cost. Empty queries and zero limits do not load the reranker.

### Spell correction and query rewriting

The CLI and `SearchIndex.search()` use one OpenRouter free-model request for
spelling correction, keyword rewriting, semantic query rewriting, and expansion.
Set `OPENROUTER_API_KEY` in `.env`. Non-secret settings are in
`QueryEnhancementConfig` in `lib/search_utils.py`:

| Setting | Default |
| --- | --- |
| `model` | `openrouter/free` |
| `connect_timeout_seconds` | `10` |
| `read_timeout_seconds` | `45` |
| `write_timeout_seconds` | `10` |
| `pool_timeout_seconds` | `5` |
| `max_tokens` | `4096` |

These additional transport-level safeguards are independent HTTPX inactivity budgets: connection establishment,
waiting for the next response bytes, writing request bytes, and waiting for a
pooled connection. The search-cycle generation budget above is the overall allowance for this
stage. A response may outlast a single read-inactivity interval while data keeps
arriving, but it must still respect the generation-stage budget. Transport
timeout failures identify the IO phase in the enhancement status.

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

The CLI logs enhancement, keyword retrieval, semantic retrieval, RRF,
cross-encoder reranking, batch, and total search durations to stderr, in milliseconds using a monotonic clock. Failures
also log duration and exception type. Timing logs omit query text, message
content, API keys, and raw provider responses.

CLI stdout is a JSON object containing `duration_ms` and `results`; `--explain`
also includes `query`. Total duration covers enhancement and retrieval, including
lazy embedding-model loading, but excludes argument parsing, database/index
opening, and output serialization. The Python `SearchIndex.search()` API retains
its list return by default; `SearchOptions(explain=True)` adds the timed response envelope.
Direct backend calls retain their existing result shapes and emit timing logs.
Configure application logging at INFO level to see those logs outside the CLI.

Python usage:

```python
from lib.inverted_index import InvertedIndex
from lib.semantic_search import SemanticSearch
from lib.search import SearchIndex
from lib.search_utils import SearchOptions
from lib.corpus import client_fetch, read_corpus

with InvertedIndex("data/tantivy") as keyword, SemanticSearch() as semantic:
    index = SearchIndex(keyword, semantic)
    document = read_corpus("data/corpus/messages.jsonl")[0]
    index.add_document(document)
    hit = keyword.search("rabbitmq")[0]
    print(client_fetch(hit))  # Authenticated client uses this RPC and request.
    print(index.search("message delivery", SearchOptions(explain=True)))
    index.remove_document(document["id"])
```

The Python example requires `DATABASE_URL` in the environment. Deletion is
available through Python; the stream contract currently represents upserts only.
A deletion is not retained as a stream tombstone and replay can restore it.
Search performs no permission filtering; an app-facing retrieval service must
enforce access using the retained metadata. This setup does not include an HTTP
API or answer generation.

## Answers, summaries, and citations

```sh
# Return both an answer and a summary using hybrid retrieval:
uv run --env-file .env python -m lib.generation "What do we need before indexing?"
# Answer a question with cross-encoder reranking:
uv run --env-file .env python -m lib.generation "How should we prepare the staging database?" --method answer --rerank-method cross_encoder
# Summarize matching messages without query enhancement:
uv run --env-file .env python -m lib.generation "database" --method summary --enhancement-method none
```

```python
from lib.generation import ResultGenerator
from lib.search import open_search_index
from lib.search_utils import GenerationMethod, GenerationOptions, SearchMethod, SearchOptions

options = GenerationOptions(
    method=GenerationMethod.RESULT,  # RESULT, ANSWER, or SUMMARY
    search=SearchOptions(enhancement=None, rerank="cross_encoder"),
)
with open_search_index(SearchMethod.HYBRID) as index:
    generator = ResultGenerator(index)
    result = generator.generate("How do we prepare the database?", options)
    # generator.answer(question, options) selects ANSWER;
    # generator.summarize(query, options) selects SUMMARY.
    print(result["answer"])
    print(result["summary"])
    print(result["citations"])
```

`GenerationOptions` selects the task and groups the existing retrieval,
enhancement, and reranking options. `GenerationConfig` in `search_utils.py`
controls the free model, source count, context size, and output limits. Defaults
send up to 8 distinct messages, 4,000 characters per message and 24,000 source
characters in total. Long messages prefer their matched passage. Context limits
count source characters rather than model tokens; inspect `generation.context`
for omitted or truncated messages. The generator sees the original query and
opaque source IDs with message text; routing metadata stays local. Supply only
messages the caller is authorized to read; generation uses the existing search
indexes, which do not implement permission filtering.

Responses retain `results`, query details, and phase timings, and add `answer`,
`summary`, structured `answer_statements` and `summary_statements`, `citations`,
and `generation` metadata. Unrequested sections are null. Numbered markers such
as `[1]` reference the top-level citation's `number`. Each citation contains the
canonical message ID, supplied excerpt, truncation offsets, and a locally derived
`client_fetch` RPC method/request for DMs or server-channel messages. Legacy
records without routing fields have `client_fetch: null`. Statement evidence
contains exact source quotes and character offsets in the original message.
The generator validates source membership, quote spans, and required citations;
these checks establish provenance but do not prove that a model's paraphrase is
entailed by its evidence. The model is instructed to preserve uncertainty and
conflicting information and use only the supplied messages.

Empty context skips the API and returns `no_results`. An unsupported question
returns `insufficient_evidence`; a partly supported result returns `partial`.
Invalid model output gets at most one repair attempt within the same generation
deadline (`GenerationConfig.max_attempts`, default 2 total requests). Provider
failures, persistently invalid quotes or sources, and timeouts raise errors
instead of producing an uncited answer. Model identity and separate search and
generation durations are included in successful results. Enhancement and answer
generation share the configured 20-second LLM allowance. Retrieval, reranking,
and generation run inside one 45-second end-to-end deadline; generation uses
the remaining LLM and total allowances, without starting a new search budget.

## Result evaluation

Evaluation defaults to OpenRouter free-model relevance grading. The judge receives
the original query and message text with opaque IDs, without retrieval scores,
ranks, or routing metadata. It grades every message in the supplied corpus plus
any additional retrieved messages: 0 irrelevant, 1 marginal, 2 relevant, 3 highly
relevant. Recall and F1 apply to this explicitly reported pool, rather than the
entire database. Failed or incomplete judgments stop evaluation.

```sh
# Evaluate one query with enhancement and cross-encoder reranking:
uv run --env-file .env python -m lib.evaluation --query db --rerank --enhance
# Compare retrieval and reranking using the same model judgments:
uv run --env-file .env python -m lib.evaluation --compare
# Evaluate saved results using the development labels, without API calls:
uv run python -m lib.evaluation --judge-method judgments --results-file /path/to/batch-results.json
```

Use `--corpus` for the grading pool, `--queries` for a JSONL query dataset, and
`--output` for a JSON report. Model evaluation accepts rows with `id` and `query`;
`--judge-method judgments` uses their explicit `relevance` mappings instead.
The default dataset contains 12 labeled development queries against the synthetic
corpus. Query enhancement remains disabled unless `--enhance` is supplied.

Reports contain graded judgments, brief explanations, resolved model names,
search results and phase timings, separate search/judging durations, and macro
averages of precision, recall, F1, MRR, MAP, and nDCG at each cutoff (1, 3, 5, 10).
Any grade above zero counts as relevant for binary metrics. Precision divides by
the requested cutoff even with fewer results; recall divides by the positive
judgments in the pool. F1 is `2 * precision * recall / (precision + recall)`
(or zero when both are zero), calculated per query before averaging. AP@k divides
summed precision at relevant ranks by `min(k, relevant_count)`; nDCG uses graded
gains `2**grade - 1` and log2 rank discounts. Duplicate IDs consume rank positions
but receive credit once. Model-derived grades are estimates, not human ground
truth, and free routing may resolve to different models between requests.
Judging runs after search with its own 20-second generation budget per request;
it does not consume the search request's 45-second allowance.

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
