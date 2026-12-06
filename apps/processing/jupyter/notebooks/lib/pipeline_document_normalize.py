from __future__ import annotations

from pathlib import Path

import polars as pl

from lib.constants import (
    COL_CONTENT_PREPROCESSED_FILTERED,
    COL_DOCUMENT_HASH,
    COL_DOCUMENT_NORM,
)
from lib.display import section
from lib.io_utils import sink_lazy
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# document_hash_hex — document identifier
# document_norm     — lowercased, accent-stripped, punctuation-padded text
# ---------------------------------------------------------------------------

_DOCUMENT_SCHEMA = {
    COL_DOCUMENT_HASH: pl.String,
    COL_DOCUMENT_NORM: pl.String,
}

# ---------------------------------------------------------------------------
# Input columns
# document_hash_hex               — document identifier
# content_preprocessed_filtered   — filtered document text to normalise
# ---------------------------------------------------------------------------

_INPUT_COLS = [COL_DOCUMENT_HASH, COL_CONTENT_PREPROCESSED_FILTERED]

# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

# --- Step 1: normalise text ---


def _build_normalized_lf(lf: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lf.with_columns(
            pl.col(COL_CONTENT_PREPROCESSED_FILTERED)
            # build_data_el.py: normalize line endings
            .str.replace_all(r"\r\n|\r", "\n")
            .str.replace_all(r"\n{2,}", "\n")
            .str.strip_chars_end("\n")
            # normalize_data.py: lowercase — str.to_lowercase() ≡ Python .lower()
            # greek-bert uses .lower() not .casefold() to preserve final-sigma distinction
            .str.to_lowercase()
            # normalize_data.py: _run_split_on_punc — pad each punctuation char with spaces
            # \p{P} matches all Unicode punctuation categories (Polars uses Rust regex crate)
            .str.replace_all(r"(\p{P})", " $1 ")
            .str.replace_all(r" {2,}", " ")
            # normalize_data.py: strip_accents_and_lowercase
            # NFD decomposes accented chars; \p{Mn} removes nonspacing combining marks (the accents)
            .str.normalize("NFD")
            .str.replace_all(r"\p{Mn}", "")
            # strip leading/trailing whitespace — punctuation padding leaves a trailing space
            # that .split() in greek-bert implicitly drops when rejoining tokens
            .str.strip_chars()
            .alias(COL_DOCUMENT_NORM)
        )
        .filter(pl.col(COL_DOCUMENT_NORM).str.len_chars() > 0)
        .select(list(_DOCUMENT_SCHEMA.keys()))
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_normalized_frame(lf: pl.LazyFrame, normalized_dir: Path, run_id: str) -> None:
    """
    Normalise filtered document text for greek-bert pretraining and sink to normalized_dir.

    Applies in order: line-ending normalisation, lowercasing, punctuation padding,
    accent stripping (NFD + remove combining marks), whitespace collapse.
    Documents that are empty after normalisation are dropped.
    """
    table_path = sink_lazy(
        _build_normalized_lf(lf.select(_INPUT_COLS)),
        normalized_dir,
        run_id,
        "Document Normalisation Pipeline: documents text normalization",
    )

    lf_sunk = load_frame(normalized_dir, run_id)

    docs_total_original = lf.select(pl.len()).collect().item()
    docs_total_processed = lf_sunk.select(pl.len()).collect().item()

    section(
        "Document Normalisation Pipeline",
        {
            "table_path": str(table_path),
            "docs_total_original": docs_total_original,
            "docs_total_processed": docs_total_processed,
            "docs_dropped": docs_total_original - docs_total_processed,
        },
    )
