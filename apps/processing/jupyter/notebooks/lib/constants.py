# =============================================================================
# Column names
# =============================================================================

# Shared / document identity
COL_DOCUMENT_HASH = "document_hash_hex"
COL_DOMAIN = "domain"

# pipeline_document_char
COL_HASH_PREFIX_PARTITION = "hash_prefix_partition"
COL_CHAR_COUNT = "char_count"
COL_NON_WS_CHAR_COUNT = "non_ws_char_count"
COL_SPECIAL_CHAR_COUNT = "special_char_count"
COL_SPECIAL_CHAR_PCT = "special_char_pct"
COL_SPECIAL_CHARS = "special_chars"
COL_DETECTED_LANGUAGE = "detected_language"
COL_LANGUAGE_PROB_EL = "language_prob_el"

# pipeline_document_sanitize
COL_CONTENT = "content"
COL_CONTENT_PREPROCESSED_SANITIZED = "content_preprocessed_sanitized"
COL_CONTENT_SANITIZE_MODIFIED = "content_sanitize_modified"
COL_SANITIZE_BLOCK_HTML_MODIFIED = "sanitize_block_html_modified"
COL_SANITIZE_INLINE_HTML_MODIFIED = "sanitize_inline_html_modified"
COL_SANITIZE_WHITESPACE_MODIFIED = "sanitize_whitespace_modified"
COL_SANITIZE_PII_MODIFIED = "sanitize_pii_modified"
COL_SANITIZE_GARBAGE_CHARS_MODIFIED = "sanitize_garbage_chars_modified"
COL_SANITIZE_LATEX_MODIFIED = "sanitize_latex_modified"
COL_SANITIZE_EMOTICONS_MODIFIED = "sanitize_emoticons_modified"

# pipeline_document_text_unit — per-sentence columns
COL_TEXT_UNIT_INDEX = "text_unit_index"
COL_TEXT_UNIT_TEXT = "text_unit_text"
COL_TEXT_UNIT_HAS_PUNCT = "text_unit_has_punct"
COL_TEXT_UNIT_TOKEN_COUNT = "text_unit_token_count"
COL_TEXT_UNIT_TOKEN_COUNT_NO_STOPWORDS = "text_unit_token_count_no_stopwords"
COL_TEXT_UNIT_TOKENS = "text_unit_tokens"
COL_TEXT_UNIT_TOKENS_NO_STOPWORDS = "text_unit_tokens_no_stopwords"
COL_TEXT_UNIT_ABBREVS = "text_unit_abbrevs"
COL_TEXT_UNIT_MAX_WORD_LEN = "text_unit_max_word_len"
COL_TEXT_UNIT_TOKENS_SAMPLE = "text_unit_tokens_sample"
COL_TEXT_UNIT_TOKENS_NO_STOPWORDS_SAMPLE = "text_unit_tokens_no_stopwords_sample"
COL_TEXT_UNIT_ABBREVS_SAMPLE = "text_unit_abbrevs_sample"

# pipeline_document_text_unit — document-level aggregations
COL_TEXT_UNIT_COUNT = "text_unit_count"
COL_TEXT_UNIT_TOTAL_TOKENS = "text_unit_total_tokens"
COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS = "text_unit_total_tokens_no_stopwords"
COL_TEXT_UNIT_STOP_WORD_RATIO = "text_unit_stop_word_ratio"
COL_TEXT_UNIT_AVG_TOKENS = "text_unit_avg_tokens"

# pipeline_document_filter
COL_CONTENT_PREPROCESSED_FILTERED = "content_preprocessed_filtered"
COL_CONTENT_FILTER_MODIFIED = "content_filter_modified"
COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO = "document_modern_greek_char_ratio"
COL_TEXT_UNITS_TOTAL = "text_units_total"
COL_TEXT_UNITS_KEPT = "text_units_kept"
COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS = "text_units_dropped_zero_modern_greek_chars"
COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO = "text_units_dropped_low_modern_greek_ratio"
COL_TEXT_UNITS_DROPPED_DUPE = "text_units_dropped_duplicate"
COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS = "text_units_dropped_concatenated_words"
COL_FILTER_ZERO_MODERN_GREEK_MODIFIED = "filter_zero_modern_greek_modified"
COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED = "filter_low_modern_greek_ratio_modified"
COL_FILTER_DEDUP_MODIFIED = "filter_dedup_modified"
COL_FILTER_CONCATENATED_WORDS_MODIFIED = "filter_concatenated_words_modified"
COL_DOCS_DROPPED_SINGLE_TEXT_UNIT = "docs_dropped_single_text_unit"

# pipeline_document_normalize
COL_DOCUMENT_NORM = "document_norm"

# io_utils.size_shards_by_source
COL_FILES = "files"
COL_COMPRESSED_BYTES = "compressed_bytes"
COL_DECOMPRESSED_BYTES = "decompressed_bytes"
