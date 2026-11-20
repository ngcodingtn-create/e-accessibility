-- Neon Postgres schema for the RAG chunks. Run with: npm run db:setup
-- Every statement is safe to run again. Statements are separated by a semicolon at the end of a line.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per Chunk (see lib/types.ts). Dates stay as ISO text ("2026-11-20") so they come back
-- exactly as written and still sort correctly.
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id     text PRIMARY KEY,
  source       text NOT NULL,
  procedure_id text NOT NULL,
  lang         text NOT NULL CHECK (lang IN ('ar', 'fr')),
  title        text NOT NULL,
  section      text NOT NULL DEFAULT '',
  text         text NOT NULL,
  source_url   text NOT NULL,
  saved_on     text NOT NULL,
  valid_from   text,
  valid_to     text,
  status       text NOT NULL DEFAULT 'unknown' CHECK (status IN ('in_force', 'abrogated', 'unknown')),
  -- tokenize(text).join(" ") from lib/normalize.ts (normalized + light stemming), filled by scripts/ingest.ts
  text_norm    text NOT NULL,
  tsv          tsvector GENERATED ALWAYS AS (to_tsvector('simple', text_norm)) STORED,
  embedding    vector(768)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_procedure_id_idx ON chunks (procedure_id);

CREATE INDEX IF NOT EXISTS chunks_source_idx ON chunks (source);

-- Conversations. `owner` is the anonymous id in the browser's derja_uid cookie (no accounts yet):
-- a browser sees only its own conversations.
CREATE TABLE IF NOT EXISTS conversations (
  id          text PRIMARY KEY,
  owner       text NOT NULL,
  title       text NOT NULL DEFAULT '',
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS conversations_owner_updated_idx ON conversations (owner, updated_at DESC);

-- One row per chat message, in the AI SDK's UIMessage shape (parts include the search results,
-- so the sources show again when a conversation is reopened).
CREATE TABLE IF NOT EXISTS messages (
  conversation_id text NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
  id              text NOT NULL,
  position        int NOT NULL,
  role            text NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
  parts           jsonb NOT NULL,
  created_at      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (conversation_id, id)
);

CREATE INDEX IF NOT EXISTS messages_conversation_position_idx ON messages (conversation_id, position);
