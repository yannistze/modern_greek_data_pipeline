"""
Low-level I/O helpers: chunked LazyFrame iteration, Delta Lake sinking, and plain-text part writing.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import polars as pl
import zstandard as zstd
from deltalake import DeltaTable, WriterProperties
from tqdm.auto import tqdm

from lib.constants import (
    COL_COMPRESSED_BYTES,
    COL_DECOMPRESSED_BYTES,
    COL_DOCUMENT_HASH,
    COL_FILES,
)
from lib.display import section
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PART_SIZE_MB = 1024
_COMPRESSION = "zstd"
_WRITER_PROPS = {"writer_properties": WriterProperties(compression=_COMPRESSION)}
_DELTA_OVERWRITE_OPTS: dict = {"delta_write_options": {"schema_mode": "overwrite", **_WRITER_PROPS}}


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------


def ensure_dirs(*dirs: Path) -> None:
    """
    Create one or more directories (including parents) and print a section listing them.

    Idempotent — safe to call even if directories already exist.
    Each directory is reported as "created" or "exists" depending on whether it
    was created by this call.
    """
    status: dict[str, str] = {}
    for d in dirs:
        existed = d.exists()
        d.mkdir(parents=True, exist_ok=True)
        status[str(d)] = "exists" if existed else "created"
    section("Pipeline Directories", status)


# ---------------------------------------------------------------------------
# Chunk iteration
# ---------------------------------------------------------------------------


def iter_chunks(
    lf: pl.LazyFrame,
    cols: list[str],
    chunk_size: int,
) -> Iterator[tuple[int, pl.DataFrame]]:
    """
    Yield successive (part, chunk) tuples of ``chunk_size`` rows from a LazyFrame.

    Only the columns listed in ``cols`` are materialised per chunk, keeping
    memory usage proportional to chunk size regardless of corpus size.

    Uses collect_batches() (streaming, evaluates the plan once).
    Row order is not guaranteed.
    """
    yield from enumerate(lf.select(cols).collect_batches(chunk_size=chunk_size))


# ---------------------------------------------------------------------------
# Delta Lake sinking
# ---------------------------------------------------------------------------


def _delta_path(out_dir: Path, run_id: str) -> Path:
    return out_dir / run_id


def sink_lazy(
    lf: pl.LazyFrame,
    out_dir: Path,
    run_id: str,
    desc: str,
    *,
    mode: str = "overwrite",
    sort_by: list[str] | None = None,
    verbose: bool = True,
) -> Path:
    """Stream a LazyFrame to a Delta table."""
    if verbose:
        print(f"{desc} streaming ...", flush=True)

    table_path = _delta_path(out_dir, run_id)
    opts = (
        _DELTA_OVERWRITE_OPTS if mode == "overwrite" else {"delta_write_options": {**_WRITER_PROPS}}
    )

    if sort_by:
        lf = lf.sort(sort_by)

    lf.sink_delta(table_path, mode=mode, **opts)

    if verbose:
        print(f"{desc} done", flush=True)

    return table_path


# ---------------------------------------------------------------------------
# Delta overwrite helpers
# ---------------------------------------------------------------------------


def join_and_sink_atomic(
    parts_dir: Path,
    run_id: str,
    join_lf: pl.LazyFrame,
    desc: str,
    sort_by: list[str] | None = None,
) -> Path:
    """
    Load existing Delta table, left-join new columns from join_lf, and overwrite.

    All existing documents are retained — those absent from join_lf receive nulls
    for the new columns, preserving the full corpus for cross-pipeline analysis.

    Compacts and vacuums old Delta versions after the overwrite.
    """
    lf = load_frame(parts_dir, run_id).join(join_lf, on=COL_DOCUMENT_HASH, how="left")
    sink_lazy(lf, parts_dir, run_id, desc, sort_by=sort_by)
    return compact_delta(parts_dir, run_id)


# ---------------------------------------------------------------------------
# Delta compaction
# ---------------------------------------------------------------------------


def delete_delta_rows(out_dir: Path, run_id: str, predicate: str, desc: str) -> Path:
    """
    Delete rows matching a SQL predicate from a Delta table.

    Compacts and vacuums immediately after deletion.
    """
    table_path = _delta_path(out_dir, run_id)

    metrics = DeltaTable(table_path).delete(predicate)
    section(
        desc,
        {"predicate": predicate, "table_path": table_path, **metrics},
    )

    return compact_delta(out_dir, run_id)


def compact_delta(out_dir: Path, run_id: str) -> Path:
    """Compact Delta tables and vacuum old versions."""
    table_path = _delta_path(out_dir, run_id)

    # Re-load the DeltaTable after each operation so it reads the latest log version —
    # reusing a single instance would compact/vacuum against a stale snapshot and miss
    # files added by the preceding delete/compact transaction.
    DeltaTable(table_path).optimize.compact(writer_properties=_WRITER_PROPS["writer_properties"])
    DeltaTable(table_path).vacuum(
        retention_hours=0, enforce_retention_duration=False, dry_run=False
    )

    return table_path


# ---------------------------------------------------------------------------
# Plain-text sinking
# ---------------------------------------------------------------------------


def write_text_parts(
    lf: pl.LazyFrame,
    col: str,
    out_dir: Path,
    run_id: str,
    chunk_size: int,
    desc: str,
    separator: str = "\n\n",
    label: str = "",
) -> None:
    """
    Write a single string column to numbered zstd-compressed plain-text part files.

    Each non-null value is written followed by ``separator``.
    Chunks are buffered in memory and flushed to a new part file only when the buffer's
    estimated byte size crosses ``_PART_SIZE_MB``.
    """
    _part_size_bytes = _PART_SIZE_MB * 1024 * 1024
    total = lf.select(pl.len()).collect().item()
    paths = []
    buffer: list[str] = []
    buffered_bytes = 0
    part = 0
    cctx = zstd.ZstdCompressor(threads=-1)

    def _flush() -> None:
        nonlocal buffer, buffered_bytes, part
        _label = f"_{label}" if label else ""
        zst_path = out_dir / f"{run_id}{_label}_part{part:04d}.txt.zst"
        with zst_path.open("wb") as dst, cctx.stream_writer(dst, closefd=False) as writer:
            for value in buffer:
                writer.write((value + separator).encode())
        paths.append(zst_path)
        buffer = []
        buffered_bytes = 0
        part += 1

    with tqdm(total=total, unit="doc", desc=desc) as bar:
        for _, chunk in iter_chunks(lf, [col], chunk_size):
            for value in chunk[col].drop_nulls():
                buffer.append(value)
                buffered_bytes += len(value.encode())
            bar.update(len(chunk))

            if buffered_bytes >= _part_size_bytes:
                _flush()

        if buffer:
            _flush()

    section(
        desc,
        {
            "docs_total": total,
            "parts": len(paths),
            "paths": [str(p) for p in paths],
        },
    )


# ---------------------------------------------------------------------------
# Corpus sizing
# ---------------------------------------------------------------------------


def decompressed_size(path: Path) -> int:
    """Stream-decompress a zstd file and return its decompressed byte size."""
    dctx = zstd.ZstdDecompressor()
    total = 0
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        while chunk := reader.read(1 << 20):
            total += len(chunk)
    return total


def size_shards_by_source(
    data_location: Path | str,
    shard_glob: str,
) -> tuple[dict[str, dict[str, int]], list[Path]]:
    """
    Compute compressed/decompressed size and file count per source for every shard
    matching ``shard_glob`` under ``data_location``.

    Source name is taken from the path segment immediately following ``data``
    (e.g. ``.../data/<source>/materialized/<date>/bert_pretrain/<file>.txt.zst``).

    Returns the per-source stats dict and the sorted list of matched shard paths.
    """
    shard_paths = sorted(Path(data_location).glob(shard_glob))

    per_source: dict[str, dict[str, int]] = {}
    for shard_path in tqdm(shard_paths, unit="file", desc="Sizing shards"):
        source = shard_path.parts[shard_path.parts.index("data") + 1]
        compressed = shard_path.stat().st_size
        decompressed = decompressed_size(shard_path)

        bucket = per_source.setdefault(
            source,
            {COL_COMPRESSED_BYTES: 0, COL_DECOMPRESSED_BYTES: 0, COL_FILES: 0},
        )
        bucket[COL_COMPRESSED_BYTES] += compressed
        bucket[COL_DECOMPRESSED_BYTES] += decompressed
        bucket[COL_FILES] += 1

    return per_source, shard_paths
