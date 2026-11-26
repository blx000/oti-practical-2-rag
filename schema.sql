CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    path text PRIMARY KEY,
    version text NOT NULL
);

CREATE TABLE chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    path text NOT NULL REFERENCES documents(path) ON DELETE CASCADE,
    location text NOT NULL,
    position integer NOT NULL,
    content text NOT NULL,
    codes text[] NOT NULL,
    embedding vector(384) NOT NULL,
    search_text tsvector GENERATED ALWAYS AS (to_tsvector('russian', content)) STORED,
    UNIQUE (path, position)
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX chunks_search_gin ON chunks USING gin (search_text);
CREATE INDEX chunks_codes_gin ON chunks USING gin (codes);
