CREATE SCHEMA IF NOT EXISTS mdrn_gr_docs_sc;


CREATE TABLE IF NOT EXISTS mdrn_gr_docs_sc.documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    url TEXT NOT NULL,
    domain TEXT,
    spider_name TEXT NOT NULL,
    document_field TEXT NOT NULL,
    raw_file_path TEXT,
    processed_file_path TEXT,
    document_hash BYTEA NOT NULL UNIQUE,
    metadata JSONB NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT both_paths_or_neither CHECK (
        (raw_file_path IS NULL AND processed_file_path IS NULL) OR
        (raw_file_path IS NOT NULL AND processed_file_path IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_documents_url ON mdrn_gr_docs_sc.documents (url);

CREATE INDEX IF NOT EXISTS idx_documents_domain ON mdrn_gr_docs_sc.documents (domain);

CREATE INDEX IF NOT EXISTS idx_documents_spider_name ON mdrn_gr_docs_sc.documents (spider_name);

CREATE INDEX IF NOT EXISTS idx_documents_document_field ON mdrn_gr_docs_sc.documents (document_field);

CREATE INDEX IF NOT EXISTS idx_documents_raw_file_path ON mdrn_gr_docs_sc.documents (raw_file_path);

CREATE INDEX IF NOT EXISTS idx_documents_processed_file_path ON mdrn_gr_docs_sc.documents (processed_file_path);

CREATE INDEX IF NOT EXISTS idx_documents_created_at ON mdrn_gr_docs_sc.documents (created_at);


CREATE TABLE IF NOT EXISTS mdrn_gr_docs_sc.pagination_checkpoint (
    url TEXT PRIMARY KEY,
    spider_name TEXT NOT NULL,
    last_page INTEGER NOT NULL,
    page_size INTEGER NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_pagination_checkpoint_spider_name ON mdrn_gr_docs_sc.pagination_checkpoint (spider_name);

CREATE INDEX IF NOT EXISTS idx_pagination_checkpoint_created_at ON mdrn_gr_docs_sc.pagination_checkpoint (created_at);

CREATE INDEX IF NOT EXISTS idx_pagination_checkpoint_updated_at ON mdrn_gr_docs_sc.pagination_checkpoint (updated_at);


-- Supports optional TTL: if last_checked older than TTL, re-download (default: no expiration)
CREATE TABLE IF NOT EXISTS mdrn_gr_docs_sc.downloaded_file_urls (
    url_hash BYTEA PRIMARY KEY,  -- Blake3 hash of the URL
    url TEXT NOT NULL,
    spider_name TEXT NOT NULL,
    first_seen TIMESTAMPTZ DEFAULT NOW() NOT NULL,
    last_checked TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_downloaded_file_urls_spider_name ON mdrn_gr_docs_sc.downloaded_file_urls (spider_name);

CREATE INDEX IF NOT EXISTS idx_downloaded_file_urls_last_checked ON mdrn_gr_docs_sc.downloaded_file_urls (last_checked);