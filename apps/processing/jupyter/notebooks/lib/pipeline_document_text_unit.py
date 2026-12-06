from __future__ import annotations

from pathlib import Path

import polars as pl

from lib.constants import (
    COL_CONTENT_PREPROCESSED_FILTERED,
    COL_DOCUMENT_HASH,
    COL_HASH_PREFIX_PARTITION,
    COL_TEXT_UNIT_ABBREVS,
    COL_TEXT_UNIT_ABBREVS_SAMPLE,
    COL_TEXT_UNIT_AVG_TOKENS,
    COL_TEXT_UNIT_COUNT,
    COL_TEXT_UNIT_HAS_PUNCT,
    COL_TEXT_UNIT_INDEX,
    COL_TEXT_UNIT_MAX_WORD_LEN,
    COL_TEXT_UNIT_STOP_WORD_RATIO,
    COL_TEXT_UNIT_TEXT,
    COL_TEXT_UNIT_TOKEN_COUNT,
    COL_TEXT_UNIT_TOKEN_COUNT_NO_STOPWORDS,
    COL_TEXT_UNIT_TOKENS,
    COL_TEXT_UNIT_TOKENS_NO_STOPWORDS,
    COL_TEXT_UNIT_TOKENS_NO_STOPWORDS_SAMPLE,
    COL_TEXT_UNIT_TOKENS_SAMPLE,
    COL_TEXT_UNIT_TOTAL_TOKENS,
    COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS,
)
from lib.display import section
from lib.io_utils import join_and_sink_atomic, sink_lazy
from lib.loaders import load_frame
from lib.polars_spacy_greek_nlp import doc_to_text_units_lf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_SAMPLE_SIZE: int = 5

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# hash_prefix_partition                    — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex                        — document identifier
# text_unit_index                          — 0-based position within document       (List[Int32])
# text_unit_text                           — text unit text                          (List[String])
# text_unit_token_count                    — word token count (punctuation excluded) (List[Int32])
# text_unit_token_count_no_stopwords       — token count after stopword removal      (List[Int32])
# text_unit_max_word_len                   — char length of longest pure-Modern-Greek token (Basic + Extended Greek only) (List[Int32])
# text_unit_has_punct                      — True if unit contains .!?,; punctuation (List[Boolean])
# text_unit_tokens_sample                  — up to _SAMPLE_SIZE word tokens, per unit          (List[List[String]])
# text_unit_tokens_no_stopwords_sample     — up to _SAMPLE_SIZE tokens after stopword removal, per unit (List[List[String]])
# text_unit_abbrevs_sample                 — up to _SAMPLE_SIZE abbreviations found, per unit  (List[List[String]])
# ---------------------------------------------------------------------------
_TEXT_UNIT_SCHEMA: dict[str, pl.PolarsDataType] = {
    COL_HASH_PREFIX_PARTITION: pl.Int32,
    COL_DOCUMENT_HASH: pl.String,
    COL_TEXT_UNIT_INDEX: pl.List(pl.Int32),
    COL_TEXT_UNIT_TEXT: pl.List(pl.String),
    COL_TEXT_UNIT_TOKEN_COUNT: pl.List(pl.Int32),
    COL_TEXT_UNIT_TOKEN_COUNT_NO_STOPWORDS: pl.List(pl.Int32),
    COL_TEXT_UNIT_MAX_WORD_LEN: pl.List(pl.Int32),
    COL_TEXT_UNIT_HAS_PUNCT: pl.List(pl.Boolean),
    COL_TEXT_UNIT_TOKENS_SAMPLE: pl.List(pl.List(pl.String)),
    COL_TEXT_UNIT_TOKENS_NO_STOPWORDS_SAMPLE: pl.List(pl.List(pl.String)),
    COL_TEXT_UNIT_ABBREVS_SAMPLE: pl.List(pl.List(pl.String)),
}

# ---------------------------------------------------------------------------
# Aggregation schemas  (joined into documents/)
# Pre-filter: text_unit_count, text_unit_total_tokens, …
# Post-filter: text_unit_count_filtered, text_unit_total_tokens_filtered, …
# document_hash_hex                              — document identifier
# text_unit_count[_filtered]                     — number of text units in the document
# text_unit_total_tokens[_filtered]              — sum of text_unit_token_count across all units
# text_unit_total_tokens_no_stopwords[_filtered] — sum of text_unit_token_count_no_stopwords
# text_unit_stop_word_ratio[_filtered]           — 1 − total_tokens_no_stopwords / total_tokens
# text_unit_avg_tokens[_filtered]                — total_tokens / text_unit_count
# ---------------------------------------------------------------------------
_AGG_SCHEMA: dict[str, pl.PolarsDataType] = {
    COL_DOCUMENT_HASH: pl.String,
    COL_TEXT_UNIT_COUNT: pl.UInt32,
    COL_TEXT_UNIT_TOTAL_TOKENS: pl.Int32,
    COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS: pl.Int32,
    COL_TEXT_UNIT_STOP_WORD_RATIO: pl.Float64,
    COL_TEXT_UNIT_AVG_TOKENS: pl.Float64,
}

_AGG_SCHEMA_FILTERED: dict[str, pl.PolarsDataType] = {
    COL_DOCUMENT_HASH: pl.String,
    COL_TEXT_UNIT_COUNT + "_filtered": pl.UInt32,
    COL_TEXT_UNIT_TOTAL_TOKENS + "_filtered": pl.Int32,
    COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS + "_filtered": pl.Int32,
    COL_TEXT_UNIT_STOP_WORD_RATIO + "_filtered": pl.Float64,
    COL_TEXT_UNIT_AVG_TOKENS + "_filtered": pl.Float64,
}

# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

# --- Step 1: text unit splitting and token stats ---


def _split_into_text_units(lf: pl.LazyFrame, content_col: str) -> pl.LazyFrame:
    lf_text_units = doc_to_text_units_lf(
        lf,
        doc_id_cols=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
        content_col=content_col,
    )
    return _add_sample_columns(lf_text_units)


# --- Step 2: truncate token lists to sample size ---


def _add_sample_columns(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Truncate each text unit's token/abbreviation list to ``_SAMPLE_SIZE`` entries.
    """
    return lf.with_columns(
        pl.col(COL_TEXT_UNIT_TOKENS)
        .list.eval(pl.element().list.head(_SAMPLE_SIZE))
        .alias(COL_TEXT_UNIT_TOKENS_SAMPLE),
        pl.col(COL_TEXT_UNIT_TOKENS_NO_STOPWORDS)
        .list.eval(pl.element().list.head(_SAMPLE_SIZE))
        .alias(COL_TEXT_UNIT_TOKENS_NO_STOPWORDS_SAMPLE),
        pl.col(COL_TEXT_UNIT_ABBREVS)
        .list.eval(pl.element().list.head(_SAMPLE_SIZE))
        .alias(COL_TEXT_UNIT_ABBREVS_SAMPLE),
    )


# --- Step 3: aggregate text unit rows to document-level statistics ---


def _text_units_to_doc_agg_lf(text_units_lf: pl.LazyFrame, *, filtered: bool) -> pl.LazyFrame:
    """
    Reduce each document's per-text-unit lists to document-level scalar statistics.
    """
    schema = _AGG_SCHEMA_FILTERED if filtered else _AGG_SCHEMA
    col_count, col_total, col_nosw, col_swr, col_avg = list(schema.keys())[1:]
    return (
        text_units_lf.select(
            COL_DOCUMENT_HASH,
            pl.col(COL_TEXT_UNIT_INDEX).list.len().cast(pl.UInt32).alias(col_count),
            pl.col(COL_TEXT_UNIT_TOKEN_COUNT).list.sum().alias(col_total),
            pl.col(COL_TEXT_UNIT_TOKEN_COUNT_NO_STOPWORDS).list.sum().alias(col_nosw),
        )
        .with_columns(
            pl.when(pl.col(col_total) > 0)
            .then(1.0 - pl.col(col_nosw) / pl.col(col_total).cast(pl.Float64))
            .alias(col_swr),
            pl.when(pl.col(col_count) > 0)
            .then(pl.col(col_total).cast(pl.Float64) / pl.col(col_count))
            .alias(col_avg),
        )
        .select(list(schema.keys()))
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_document_text_unit_frame(
    lf: pl.LazyFrame,
    text_units_dir: Path,
    documents_dir: Path,
    run_id: str,
    content_col: str,
) -> None:
    """
    Split documents into text units and compute per-text-unit token statistics.

    Pass content_col=COL_CONTENT_PREPROCESSED_SANITIZED for the pre-filter run,
    or content_col=COL_CONTENT_PREPROCESSED_FILTERED for the post-filter run.
    """
    lf_text_units = lf.select([COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH, content_col]).pipe(
        _split_into_text_units, content_col
    )

    table_path = sink_lazy(
        lf_text_units.select(list(_TEXT_UNIT_SCHEMA.keys())).cast(_TEXT_UNIT_SCHEMA),
        text_units_dir,
        run_id,
        desc="Text Unit Pipeline: document → text unit splitting & token stats",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    lf_text_units_sunk = load_frame(text_units_dir, run_id)

    lf_agg = lf_text_units_sunk.pipe(
        _text_units_to_doc_agg_lf,
        filtered=(content_col == COL_CONTENT_PREPROCESSED_FILTERED),
    )

    documents_table_path = join_and_sink_atomic(
        documents_dir,
        run_id,
        lf_agg,
        "Text Unit Pipeline: documents stats aggregation",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    section(
        "Text Unit Pipeline",
        {
            "table_path": str(table_path),
            "documents_table_path": str(documents_table_path),
            "docs_total_original": lf.select(pl.len()).collect().item(),
            "text_units_total": lf_text_units_sunk.select(
                pl.col(COL_TEXT_UNIT_INDEX).list.len().sum()
            )
            .collect()
            .item(),
        },
    )
