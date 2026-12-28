# Message corpus

`messages.jsonl` contains 24 synthetic messages: 12 direct messages across three
conversations and 12 server channel messages across four channels in two servers.
All users, containers, and messages have synthetic IDs. These fixtures are for
local search development; their IDs do not resolve to messages on a real server.
Replace the file or import an export with actual IDs to fetch real messages.

Each line is a JSON object. The same contract is used by RabbitMQ ingestion and
`SearchIndex.add_document`. `normalize_message` in `lib/corpus.py` validates it.

| Field | Direct message | Server channel message |
| --- | --- | --- |
| `message_type` | `direct_message` | `channel_message` |
| `message_id` | Required UUID of the original message | Required UUID of the original message |
| `content` | Required string | Required string |
| `author_id` | Required author UUID | Required author UUID |
| `receiver_id` | Required recipient UUID | Omitted |
| `dm_id` | Required conversation UUID (FRNKSTN friendship ID) | Omitted |
| `server_id` | Omitted | Required server UUID |
| `channel_id` | Omitted | Required channel UUID |
| `id` | Derived scoped index key | Derived scoped index key |

`id` is `direct_message:<dm_id>:<message_id>` or
`channel_message:<server_id>:<channel_id>:<message_id>`. The original
`message_id` remains separate for client requests. Scoped IDs prevent collisions
between different conversations, channels, and message types. A supplied `id`
must agree with the derived key. UUIDs are normalized to lowercase canonical form.

Other JSON metadata is retained, including DM `read`, channel `edited`,
`author_username`, and `tagged_users` when provided by the publisher. Both
Tantivy's stored document and pgvector's JSONB document retain the complete
record with each chunk. Only chunk text is indexed or embedded. Search returns
one result per original message, with full `content` and `score`. The CLI also
returns `matched_chunk` (text, index, character offsets); hybrid results include
per-backend rank/score/chunk evidence in `retrieval`. Client fetch identifiers
always refer to the original message, never to an internal chunk key.

## Fetch a hit in the client

The contract follows the current local FRNKSTN protobuf definitions:
`frnkstn-proto/proto/dms/v1/dms.proto` and
`frnkstn-proto/proto/servers/v1/messages.proto`.

| Message type | RPC | Request body |
| --- | --- | --- |
| Direct message | `dms.v1.DMService/GetMessage` | `{"item": {"dm_id": "...", "message_id": "..."}}` |
| Channel message | `servers.v1.ServerService/GetMessage` | `{"server_id": "...", "channel_id": "...", "message_id": "..."}` |

`client_fetch(hit)` builds this method/request pair. The client uses its existing
authenticated gRPC connection to make the request. For navigation, use `dm_id`
to open the conversation, or `server_id` and `channel_id` to open the channel,
then use `message_id` to locate the original message. The API may return not found
or permission denied if a message was deleted or access has changed.

Search itself still needs permission filtering before results are exposed to
users. Participant and container IDs provide authorization context, not grants;
check current DM participation and server/channel permissions on the server.

## Validate and load

From the repository root:

```sh
uv run python -m lib.corpus data/corpus/messages.jsonl --validate-only
# Keyword-only import, no Postgres or embedding model required:
uv run --env-file .env python -m lib.corpus data/corpus/messages.jsonl --keyword-only
# Import into both backends:
uv run --env-file .env python -m lib.corpus data/corpus/messages.jsonl
```

The importer validates the full file before writing. Invalid records and duplicate
keys include their line number in the error. Importing the same file again
replaces the same scoped IDs. A backend failure can leave a partial import;
retrying repairs it. Do not run an import alongside another writer to the same
Tantivy directory.

The message contract replaces the old generic `{id, content}` ingestion format.
Update publishers to send message routing metadata. Existing documents remain
readable, but legacy records lack the IDs needed for client lookup; rebuild the
indexes from a complete export with routing metadata rather than relying on
those records.
