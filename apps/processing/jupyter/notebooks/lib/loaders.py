"""Data loaders for all pipeline inputs and outputs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import humanize
import polars as pl

from lib.display import section

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PROCESSED_DIR_NAME = "processed"
_PROCESSED_PART_EXT = "_part*.jsonl.zst"
_SENTINEL_SUFFIX = "_sentinel.jsonl"

# ---------------------------------------------------------------------------
# Sentinel
# ---------------------------------------------------------------------------


def load_sentinel(data_location: Path | str, spider_name: str) -> pl.DataFrame:
    """Load all sentinel files for a spider and print a combined crawl summary."""
    files = sorted(
        Path(data_location).glob(f"{spider_name}/{_PROCESSED_DIR_NAME}/**/*{_SENTINEL_SUFFIX}")
    )
    if not files:
        raise FileNotFoundError(
            f"No sentinel files found for spider '{spider_name}' in {data_location}"
        )

    df = pl.concat([pl.read_json(f) for f in files], how="diagonal_relaxed")

    rows = []
    for row in df.iter_rows(named=True):
        stats = row["stats"]
        start = stats.get("start_time")
        end = row.get("crawl_completed_at")
        duration_min = None
        if start and end:
            duration_min = round(
                (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60,
                1,
            )
        rows.append(
            {
                "crawled_at": end,
                "duration_min": duration_min,
                "items_scraped": stats.get("item_scraped_count"),
                "docs_inserted": stats.get("pipeline/document_storage/documents_inserted_db"),
                "docs_skipped_dup": stats.get(
                    "pipeline/document_storage/documents_skipped_duplicate"
                ),
                "urls_new": stats.get("pipeline/url_dedup/urls_new_will_download"),
                "urls_cached": stats.get("pipeline/url_dedup/urls_cached_skipped"),
                "files_downloaded": stats.get("file_count"),
                "docx_extracted": stats.get("pipeline/file_content/docx_extracted"),
                "pdf_extracted": stats.get("pipeline/file_content/pdf_extracted"),
                "content_empty": stats.get("pipeline/file_content/content_empty"),
            }
        )
    section(f"Crawl Summary: `{spider_name}` ({len(files)} runs)", rows)

    return df


# ---------------------------------------------------------------------------
# Raw scraped dataset
# ---------------------------------------------------------------------------


def _dtype_to_dict(dtype) -> str | dict:
    """Recursively convert a Polars dtype to a JSON-serialisable structure."""
    if isinstance(dtype, pl.Struct):
        return {field.name: _dtype_to_dict(field.dtype) for field in dtype.fields}
    if isinstance(dtype, pl.List):
        return {"List": _dtype_to_dict(dtype.inner)}
    return str(dtype)


def load_data(data_location: Path | str, spider_name: str) -> tuple[pl.LazyFrame, int]:
    """Lazily scan all ``*_part*.jsonl.zst`` files for a spider under data_location."""
    files = sorted(
        Path(data_location).glob(f"{spider_name}/{_PROCESSED_DIR_NAME}/**/*{_PROCESSED_PART_EXT}")
    )
    if not files:
        raise FileNotFoundError(
            f"No processed files found for spider '{spider_name}' in {data_location}"
        )

    lf = pl.scan_ndjson(files)

    row_count = lf.select(pl.len()).collect().item()
    total_size = humanize.naturalsize(sum(f.stat().st_size for f in files), binary=False)
    section("Data Schema", {k: _dtype_to_dict(v) for k, v in lf.collect_schema().items()})
    section(
        "Data Stats",
        {
            "rows_loaded": row_count,
            "files_count": len(files),
            "total_size": total_size,
            "files": [str(f) for f in files],
        },
    )

    return lf, row_count


# ---------------------------------------------------------------------------
# Pipeline parquet outputs
# ---------------------------------------------------------------------------


def load_frame(parts_dir: Path, run_id: str) -> pl.LazyFrame:
    """Lazily scan the Delta table written by ``sink_lazy`` / ``process_and_sink``."""
    table_path = str(parts_dir / run_id)
    return pl.scan_delta(table_path)
