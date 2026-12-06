from __future__ import annotations

from pathlib import Path

import polars as pl

from lib.constants import (
    COL_CONTENT,
    COL_DOCUMENT_HASH,
    COL_DOMAIN,
    COL_HASH_PREFIX_PARTITION,
)
from lib.display import section
from lib.io_utils import sink_lazy
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# hash_prefix_partition — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex     — document identifier
# content               — raw scraped content
# domain                — source domain
# ---------------------------------------------------------------------------
_DOCUMENT_SCHEMA = {
    COL_HASH_PREFIX_PARTITION: pl.Int32,
    COL_DOCUMENT_HASH: pl.String,
    COL_CONTENT: pl.String,
    COL_DOMAIN: pl.String,
}

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _build_delta_lf(lf: pl.LazyFrame) -> pl.LazyFrame:
    return (
        lf.with_columns(
            pl.col(COL_DOCUMENT_HASH)
            .str.slice(0, 2)
            .str.to_integer(base=16)
            .alias(COL_HASH_PREFIX_PARTITION)
        )
        .select(list(_DOCUMENT_SCHEMA.keys()))
        .cast(_DOCUMENT_SCHEMA)
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_delta_frame(
    lf: pl.LazyFrame,
    checkpoint_transformed_dir: Path,
    run_id: str,
) -> None:
    """Convert raw JSONL LazyFrame to an ordered Delta table."""
    table_path = sink_lazy(
        _build_delta_lf(lf),
        checkpoint_transformed_dir,
        run_id,
        desc="Delta Conversion Pipeline: jsonl → delta conversion",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    lf_sunk = load_frame(checkpoint_transformed_dir, run_id)
    docs_total = lf_sunk.select(pl.len()).collect().item()

    section(
        "Delta Conversion Pipeline",
        {
            "table_path": str(table_path),
            "docs_total": docs_total,
        },
    )
