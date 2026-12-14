CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS data_versions (
    version text PRIMARY KEY,
    loaded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sections (
    version text NOT NULL REFERENCES data_versions ON DELETE CASCADE,
    book text NOT NULL,
    section text NOT NULL,
    chapter int NOT NULL,
    chapter_title text NOT NULL,
    section_title text NOT NULL,
    PRIMARY KEY (version, book, section)
);

CREATE TABLE IF NOT EXISTS chunks (
    version text NOT NULL,
    id text NOT NULL,
    book text NOT NULL,
    section text NOT NULL,
    page_start int NOT NULL CHECK (page_start >= 1),
    page_end int NOT NULL CHECK (page_end >= page_start),
    text text NOT NULL CHECK (text <> ''),
    search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    embedding vector NOT NULL,
    PRIMARY KEY (version, id),
    FOREIGN KEY (version, book, section) REFERENCES sections ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS chunks_search ON chunks USING gin (search);
