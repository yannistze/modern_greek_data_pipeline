from __future__ import annotations

from pathlib import Path

import polars as pl
from lingua import Language, LanguageDetector
from tqdm.auto import tqdm

from lib.constants import (
    COL_CHAR_COUNT,
    COL_CONTENT,
    COL_DETECTED_LANGUAGE,
    COL_DOCUMENT_HASH,
    COL_DOMAIN,
    COL_HASH_PREFIX_PARTITION,
    COL_LANGUAGE_PROB_EL,
    COL_NON_WS_CHAR_COUNT,
    COL_SPECIAL_CHAR_COUNT,
    COL_SPECIAL_CHAR_PCT,
    COL_SPECIAL_CHARS,
)
from lib.display import section
from lib.io_utils import iter_chunks, sink_lazy
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Symbol (\p{S}) and control/format (\p{C}) characters, excluding whitespace
# separators (\p{Z}) and legitimate whitespace control chars (\t\n\r).
_SPECIAL_CHAR_RE: str = r"[\p{S}\p{C}&&[^\p{Z}\t\n\r]]"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# hash_prefix_partition  — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex      — document identifier
# domain                 — source domain
# char_count             — total character count
# non_ws_char_count      — non-whitespace character count
# special_char_count     — count of symbol/control (S/C category) characters
# special_char_pct       — special chars as % of non-whitespace chars
# special_chars          — distinct special characters found in the document
# detected_language      — Lingua ISO 639-1 language code
# language_prob_el       — Lingua confidence score for Modern Greek (0–1)
# ---------------------------------------------------------------------------
_DOCUMENT_SCHEMA = {
    COL_HASH_PREFIX_PARTITION: pl.Int32,
    COL_DOCUMENT_HASH: pl.String,
    COL_DOMAIN: pl.String,
    COL_CHAR_COUNT: pl.Int64,
    COL_NON_WS_CHAR_COUNT: pl.Int64,
    COL_SPECIAL_CHAR_COUNT: pl.Int64,
    COL_SPECIAL_CHAR_PCT: pl.Float64,
    COL_SPECIAL_CHARS: pl.List(pl.String),
    COL_DETECTED_LANGUAGE: pl.String,
    COL_LANGUAGE_PROB_EL: pl.Float64,
}

# ---------------------------------------------------------------------------
# Input columns
# hash_prefix_partition  — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex      — document identifier
# domain                 — source domain
# content                — raw document text (used for language detection, dropped after chunking)
# char_count             — total character count
# non_ws_char_count      — non-whitespace character count
# special_char_count     — count of symbol/control (S/C category) characters
# special_char_pct       — special chars as % of non-whitespace chars
# special_chars          — distinct special characters found in the document
# ---------------------------------------------------------------------------
_INPUT_COLS = [
    COL_HASH_PREFIX_PARTITION,
    COL_DOCUMENT_HASH,
    COL_DOMAIN,
    COL_CONTENT,
    COL_CHAR_COUNT,
    COL_NON_WS_CHAR_COUNT,
    COL_SPECIAL_CHAR_COUNT,
    COL_SPECIAL_CHAR_PCT,
    COL_SPECIAL_CHARS,
]

# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

# --- Step 1: char metrics ---


def _add_char_metrics(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Compute char and special char metrics for each document."""
    return (
        lf.with_columns(
            pl.col(COL_CONTENT).str.len_chars().alias(COL_CHAR_COUNT),
            pl.col(COL_CONTENT)
            .str.count_matches(r"\S")
            .cast(pl.Int64)
            .alias(COL_NON_WS_CHAR_COUNT),
            # \p{S} = symbol, \p{C} = control/format, excluding \p{Z} whitespace separators
            # and \t\n\r which are \p{Cc} control chars we want to keep as legitimate whitespace.
            # extract_all scans once; count is derived from the list to avoid a second regex pass.
            pl.col(COL_CONTENT).str.extract_all(_SPECIAL_CHAR_RE).alias("_special_chars_raw"),
        )
        .with_columns(
            pl.col("_special_chars_raw").list.len().cast(pl.Int64).alias(COL_SPECIAL_CHAR_COUNT),
            pl.col("_special_chars_raw").list.unique().list.sort().alias(COL_SPECIAL_CHARS),
        )
        .drop("_special_chars_raw")
        .with_columns(
            pl.when(pl.col(COL_NON_WS_CHAR_COUNT) > 0)
            .then((pl.col(COL_SPECIAL_CHAR_COUNT) * 100.0 / pl.col(COL_NON_WS_CHAR_COUNT)).round(4))
            .otherwise(0.0)
            .alias(COL_SPECIAL_CHAR_PCT),
        )
    )


# --- Step 2: language detection ---


def _detect_language(series: pl.Series, detector: LanguageDetector) -> pl.DataFrame:
    """
    Detection via compute_language_confidence_values_in_parallel.
    Returns per-text score lists sorted descending by confidence.
    Top language and Modern Greek score are extracted.
    """
    texts = [t or "" for t in series]
    all_scores = detector.compute_language_confidence_values_in_parallel(texts)
    detected = []
    greek_scores = []
    for scores in all_scores:
        top = scores[0].language if scores else None
        detected.append(top.iso_code_639_1.name.lower() if top else "other")
        greek_scores.append(next((s.value for s in scores if s.language == Language.GREEK), 0.0))
    return pl.from_dict(
        {COL_DETECTED_LANGUAGE: detected, COL_LANGUAGE_PROB_EL: greek_scores},
        schema={COL_DETECTED_LANGUAGE: pl.String, COL_LANGUAGE_PROB_EL: pl.Float64},
    )


# --- Step 3: assemble chunk output ---


def _process_chunk(chunk: pl.DataFrame, detector: LanguageDetector) -> pl.DataFrame:
    lang_df = _detect_language(chunk[COL_CONTENT], detector)

    return (
        chunk.drop(COL_CONTENT)
        .with_columns(
            lang_df[COL_DETECTED_LANGUAGE],
            lang_df[COL_LANGUAGE_PROB_EL],
        )
        .select(list(_DOCUMENT_SCHEMA.keys()))
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_documents_char_language_frame(
    lf: pl.LazyFrame,
    total: int,
    detector: LanguageDetector,
    documents_dir: Path,
    run_id: str,
    chunk_size: int,
) -> None:
    """
    Compute document-level char and language metrics.
    Creates the documents/ Delta table as the first pipeline step.
    """
    lf_out = lf.pipe(_add_char_metrics)

    chunks = [
        _process_chunk(chunk, detector)
        for _, chunk in tqdm(
            iter_chunks(lf_out, _INPUT_COLS, chunk_size),
            total=total // chunk_size + 1,
            unit="chunk",
            desc="Document Char & Language Metrics Pipeline: language detection",
        )
    ]
    lf_out = pl.concat(chunks).lazy()

    table_path = sink_lazy(
        lf_out,
        documents_dir,
        run_id,
        "Document Char & Language Metrics Pipeline: metrics & language detection",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    lf_sunk = load_frame(documents_dir, run_id)

    section(
        "Document Char & Language Metrics Pipeline",
        {
            "table_path": str(table_path),
            "docs_total_original": total,
            "docs_total_processed": lf_sunk.select(pl.len()).collect().item(),
        },
    )
