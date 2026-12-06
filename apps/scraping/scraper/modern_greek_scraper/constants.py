"""Constants for the Modern Greek scraper pipeline.

This module centralizes magic strings, numbers, and configuration values
used throughout the scraper to improve maintainability and readability.
"""

from typing import Final

# =============================================================================
# Pipeline Priorities
# =============================================================================
# Pipeline execution order (lower numbers run first)

# Data Processing Pipelines
PRIORITY_VALIDATION: Final[int] = 100
PRIORITY_RAW_DATA_NESTING: Final[int] = 125
PRIORITY_SCHEMA_EXTRACTION: Final[int] = 150

# Document Handling Pipelines
PRIORITY_DOCUMENT_FIELDS_INJECTION: Final[int] = 175
PRIORITY_DOCUMENT_EXTRACTION: Final[int] = 200
PRIORITY_DOCUMENT_DOWNLOAD: Final[int] = 225

# File Processing Pipelines
PRIORITY_URL_HASH: Final[int] = 215
PRIORITY_URL_DEDUPLICATION: Final[int] = 220
PRIORITY_FILE_CONTENT_EXTRACTION: Final[int] = 250
PRIORITY_CONTENT_HASH: Final[int] = 300

# Storage and Logging Pipelines
PRIORITY_DOMAIN_EXTRACTION: Final[int] = 850
PRIORITY_DOCUMENT_STORAGE: Final[int] = 900
PRIORITY_LOGGING: Final[int] = 1000

# =============================================================================
# File Type Constants
# =============================================================================
# Output file types for pipeline path management
FILE_TYPE_RAW: Final[str] = "raw"
FILE_TYPE_PROCESSED: Final[str] = "processed"

# =============================================================================
# Directory Names
# =============================================================================
# Standard directory names used in file path construction
DIR_RAW: Final[str] = "raw"
DIR_PROCESSED: Final[str] = "processed"
DIR_FILES: Final[str] = "files"

# =============================================================================
# Document File Extensions
# =============================================================================
# Supported document types and their extensions
FILE_EXT_PDF: Final[str] = ".pdf"
FILE_EXT_DOCX: Final[str] = ".docx"
FILE_EXT_CSV: Final[str] = ".csv"
FILE_EXT_TXT: Final[str] = ".txt"
FILE_EXT_JSON: Final[str] = ".json"
FILE_EXT_JSONL: Final[str] = ".jsonl"
FILE_EXT_JSONL_ZST: Final[str] = ".jsonl.zst"

# MIME type patterns for document detection
MIME_PATTERNS_PDF: Final[list[str]] = ["pdf"]
MIME_PATTERNS_WORD: Final[list[str]] = ["word", "msword"]
MIME_PATTERNS_CSV: Final[list[str]] = ["csv", "comma-separated"]
MIME_PATTERNS_TEXT: Final[list[str]] = ["text/plain"]
MIME_PATTERNS_JSON: Final[list[str]] = ["json"]

# =============================================================================
# Item Field Names
# =============================================================================
# Pre-nesting transport fields (set by spider, consumed and removed by RawDataNestingPipeline)
FIELD_SOURCE_URL_RAW: Final[str] = "_source_url"
FIELD_PAGE_NO_RAW: Final[str] = "_page_no"

# Post-nesting item fields (set by RawDataNestingPipeline, used by all downstream pipelines)
FIELD_RAW_DATA_IDX: Final[str] = "raw_data_idx"
FIELD_RAW_DATA: Final[str] = "raw_data"
FIELD_SOURCE_URL: Final[str] = "source_url"
FIELD_SPIDER_NAME: Final[str] = "spider_name"
FIELD_DOMAIN: Final[str] = "domain"
FIELD_PAGE_NO: Final[str] = "page_no"
FIELD_SCHEMA: Final[str] = "schema"
FIELD_DOCUMENTS: Final[str] = "documents"
FIELD_DOCUMENT_FIELDS: Final[str] = "_document_fields"

# Document metadata fields
FIELD_URL_HASH_HEX: Final[str] = "url_hash_hex"
FIELD_URL_HASH_BYTES: Final[str] = "_url_hash_bytes"
FIELD_CONTENT_HASH_HEX: Final[str] = "content_hash_hex"
FIELD_CONTENT_HASH_BYTES: Final[str] = "_content_hash_bytes"
FIELD_FILE_CONTENT: Final[str] = "file_content"
FIELD_SKIP_DOWNLOAD: Final[str] = "_skip_download"
FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES: Final[str] = "_download_field_name_overrides"
FIELD_SPLIT: Final[str] = "_split"

# File path fields
FIELD_RAW_FILE_PATH: Final[str] = "raw_file_path"
FIELD_PROCESSED_FILE_PATH: Final[str] = "processed_file_path"

# =============================================================================
# Stat Counter Prefixes
# =============================================================================
# Prefixes for Scrapy stats tracking
STAT_PREFIX_PIPELINE: Final[str] = "pipeline"
STAT_PREFIX_SPIDER: Final[str] = "spider"

# =============================================================================
# Database Constants
# =============================================================================
# Special marker for database operations
DB_NULL_MARKER: Final[str] = "NULL"

# =============================================================================
# File Naming Patterns
# =============================================================================
# Sentinel file suffix
SENTINEL_SUFFIX: Final[str] = "_sentinel"
