from __future__ import annotations

from pathlib import Path

import polars as pl

from lib.constants import (
    COL_CONTENT_FILTER_MODIFIED,
    COL_CONTENT_PREPROCESSED_FILTERED,
    COL_DOCS_DROPPED_SINGLE_TEXT_UNIT,
    COL_DOCUMENT_HASH,
    COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO,
    COL_FILTER_CONCATENATED_WORDS_MODIFIED,
    COL_FILTER_DEDUP_MODIFIED,
    COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED,
    COL_FILTER_ZERO_MODERN_GREEK_MODIFIED,
    COL_HASH_PREFIX_PARTITION,
    COL_TEXT_UNIT_INDEX,
    COL_TEXT_UNIT_MAX_WORD_LEN,
    COL_TEXT_UNIT_TEXT,
    COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS,
    COL_TEXT_UNITS_DROPPED_DUPE,
    COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO,
    COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS,
    COL_TEXT_UNITS_KEPT,
    COL_TEXT_UNITS_TOTAL,
)
from lib.display import section
from lib.io_utils import (
    delete_delta_rows,
    join_and_sink_atomic,
    sink_lazy,
)
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# hash_prefix_partition           — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex               — document identifier
# content_preprocessed_filtered   — text-unit-quality filtered content
# content_filter_modified         — True if filtering changed the content
# ---------------------------------------------------------------------------
_CONTENT_SCHEMA = {
    COL_HASH_PREFIX_PARTITION: pl.Int32,
    COL_DOCUMENT_HASH: pl.String,
    COL_CONTENT_PREPROCESSED_FILTERED: pl.String,
    COL_CONTENT_FILTER_MODIFIED: pl.Boolean,
}

# ---------------------------------------------------------------------------
# Stats schema  (joined into documents/)
# hash_prefix_partition                       — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex                           — document identifier
# content_filter_modified                     — True if filtering changed the content
# document_modern_greek_char_ratio            — Modern Greek chars / all Unicode letters in filtered content
# text_units_total                            — total text units before filtering
# text_units_dropped_zero_modern_greek_chars  — dropped: zero Modern Greek alpha characters
# text_units_dropped_low_modern_greek_ratio   — dropped: Modern Greek ratio < 30%
# text_units_dropped_duplicate                — dropped: case-folded exact duplicate
# text_units_dropped_concatenated_words       — dropped: longest whitespace-token exceeds 25 chars
# text_units_kept                             — retained after all filters
# filter_zero_modern_greek_modified           — True if ≥1 unit was dropped by the zero-greek filter
# filter_low_modern_greek_ratio_modified      — True if ≥1 unit was dropped by the low-greek-ratio filter
# filter_dedup_modified                       — True if ≥1 unit was dropped by the dedup filter
# filter_concatenated_words_modified          — True if ≥1 unit was dropped by the concatenated-words filter
# docs_dropped_single_text_unit               — True if the document was dropped for having ≤1 kept text unit
# ---------------------------------------------------------------------------
_STATS_SCHEMA = {
    COL_DOCUMENT_HASH: pl.String,
    COL_CONTENT_FILTER_MODIFIED: pl.Boolean,
    COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO: pl.Float64,
    COL_TEXT_UNITS_TOTAL: pl.Int32,
    COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS: pl.Int32,
    COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO: pl.Int32,
    COL_TEXT_UNITS_DROPPED_DUPE: pl.Int32,
    COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS: pl.Int32,
    COL_TEXT_UNITS_KEPT: pl.Int32,
    COL_FILTER_ZERO_MODERN_GREEK_MODIFIED: pl.Boolean,
    COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED: pl.Boolean,
    COL_FILTER_DEDUP_MODIFIED: pl.Boolean,
    COL_FILTER_CONCATENATED_WORDS_MODIFIED: pl.Boolean,
    COL_DOCS_DROPPED_SINGLE_TEXT_UNIT: pl.Boolean,
}

# ---------------------------------------------------------------------------
# Internal flag column names  (List[Boolean], one entry per text unit)
# ---------------------------------------------------------------------------

_COL_DROP_ZERO_MODERN_GREEK: str = "_drop_zero_modern_greek"
_COL_DROP_LOW_MODERN_GREEK_RATIO: str = "_drop_low_modern_greek_ratio"
_COL_DROP_DUPE: str = "_drop_dupe"
_COL_DROP_CONCATENATED_WORDS: str = "_drop_concatenated_words"


def _step(fn: object, enabled: bool, flag_col: str) -> object:
    """Return fn when enabled, otherwise a no-op that sets flag_col to all-False lists."""
    if enabled:
        return fn
    return lambda lf: lf.with_columns(
        pl.col(COL_TEXT_UNIT_TEXT).list.eval(pl.lit(False)).alias(flag_col)
    )


# ---------------------------------------------------------------------------
# Pipeline steps  (each operates on List[...] columns — one row per document)
# ---------------------------------------------------------------------------

# --- Step 1: flag text units with zero Modern Greek alpha characters ---


def _apply_filter_zero_modern_greek(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Flag text units with zero Modern Greek alpha characters.
    Covers Basic Greek (Ͱ–Ͽ) and Extended Greek (ἀ–῿) Unicode blocks.
    """
    modern_greek_chars = r"[Ͱ-Ͽἀ-῿]"
    return lf.with_columns(
        pl.col(COL_TEXT_UNIT_TEXT)
        .list.eval(pl.element().str.count_matches(modern_greek_chars) == 0)
        .alias(_COL_DROP_ZERO_MODERN_GREEK)
    )


# --- Step 2: flag text units with low Modern Greek character ratio ---


def _apply_filter_low_modern_greek_ratio(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Flag text units where Modern Greek alpha characters make up less than 30% of all alpha characters.
    Catches lines dominated by Latin chemical formulae, code, or non-Modern-Greek technical notation
    that slipped past the zero-Modern-Greek filter (which only excludes units with *no* Modern Greek at all).
    Only applied to units that passed the zero-modern-greek filter.
    """
    modern_greek_chars = r"[Ͱ-Ͽἀ-῿]"
    alpha_chars = r"\p{L}"
    threshold = 0.30

    raw_low_ratio = pl.col(COL_TEXT_UNIT_TEXT).list.eval(
        pl.when(pl.element().str.count_matches(alpha_chars) > 0)
        .then(
            pl.element().str.count_matches(modern_greek_chars).cast(pl.Float64)
            / pl.element().str.count_matches(alpha_chars).cast(pl.Float64)
        )
        .otherwise(pl.lit(0.0))
        < threshold
    )

    return (
        lf.with_columns(raw_low_ratio.alias("_raw_low_ratio"))
        .with_columns(
            (
                pl.col("_raw_low_ratio").list.eval(pl.element().cast(pl.Int8))
                * pl.col(_COL_DROP_ZERO_MODERN_GREEK)
                .list.eval(~pl.element().cast(pl.Boolean))
                .list.eval(pl.element().cast(pl.Int8))
            )
            .list.eval(pl.element().cast(pl.Boolean))
            .alias(_COL_DROP_LOW_MODERN_GREEK_RATIO)
        )
        .drop("_raw_low_ratio")
    )


# --- Step 3: flag case-folded duplicate text units within each document ---


def _apply_filter_dedup(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Flag lowercased exact duplicate text units within each document.
    Only applied to units that passed both the zero-modern-greek and low-modern-greek-ratio filters.

    is_duplicated() marks ALL occurrences of a value; ANDing with ~is_first_distinct()
    keeps only the non-first duplicates (i.e. drops second+ occurrences, keeps first).
    """
    raw_dupe = pl.col(COL_TEXT_UNIT_TEXT).list.eval(
        pl.element().str.to_lowercase().is_duplicated()
        & ~pl.element().str.to_lowercase().is_first_distinct()
    )
    not_prev_dropped = (
        pl.col(_COL_DROP_ZERO_MODERN_GREEK)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_LOW_MODERN_GREEK_RATIO)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
    ).list.eval(pl.element().cast(pl.Boolean))

    return (
        lf.with_columns(raw_dupe.alias("_raw_dupe"))
        .with_columns(
            (
                pl.col("_raw_dupe").list.eval(pl.element().cast(pl.Int8))
                * not_prev_dropped.list.eval(pl.element().cast(pl.Int8))
            )
            .list.eval(pl.element().cast(pl.Boolean))
            .alias(_COL_DROP_DUPE)
        )
        .drop("_raw_dupe")
    )


# --- Step 4: flag text units with concatenated words (missing spaces) ---


def _apply_filter_concatenated_words(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Flag text units where the longest pure-Modern-Greek token (Basic Greek Ͱ–Ͽ,
    Extended Greek ἀ–῿, no Latin, digits, or underscores) exceeds 25 characters.

    Real Modern Greek words rarely exceed ~20 characters; longer pure-Modern-Greek tokens
    are almost always PDF-extraction artefacts where spaces were stripped between
    words (e.g. 'Ηισχύςτωνδιατάξεων'). Scoping to pure-Modern-Greek tokens avoids
    false positives on URLs, underscore-joined wiki page names, and file paths.

    Such units are unsuitable for BERT pre-training because masked prediction
    targets span concatenated multi-word strings.

    Only applied to units that passed all prior filters.
    """
    threshold = 25

    raw_concat = pl.col(COL_TEXT_UNIT_MAX_WORD_LEN).list.eval(pl.element() > threshold)
    not_prev_dropped = (
        pl.col(_COL_DROP_ZERO_MODERN_GREEK)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_LOW_MODERN_GREEK_RATIO)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_DUPE)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
    ).list.eval(pl.element().cast(pl.Boolean))

    return (
        lf.with_columns(raw_concat.alias("_raw_concat"))
        .with_columns(
            (
                pl.col("_raw_concat").list.eval(pl.element().cast(pl.Int8))
                * not_prev_dropped.list.eval(pl.element().cast(pl.Int8))
            )
            .list.eval(pl.element().cast(pl.Boolean))
            .alias(_COL_DROP_CONCATENATED_WORDS)
        )
        .drop("_raw_concat")
    )


# --- Step 5: reduce per-unit flag lists to document-level scalars + filtered content ---


def _aggregate(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Reduce each document's per-unit flag lists to scalar drop counts and rejoin kept
    text units into a single filtered content string.
    """
    kept_mask_i8 = (
        pl.col(_COL_DROP_ZERO_MODERN_GREEK)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_LOW_MODERN_GREEK_RATIO)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_DUPE)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
        * pl.col(_COL_DROP_CONCATENATED_WORDS)
        .list.eval(~pl.element().cast(pl.Boolean))
        .list.eval(pl.element().cast(pl.Int8))
    )

    return (
        lf.with_columns(kept_mask_i8.alias("_kept_i8"))
        .with_columns(
            pl.col(_COL_DROP_ZERO_MODERN_GREEK)
            .list.len()
            .cast(pl.Int32)
            .alias(COL_TEXT_UNITS_TOTAL),
            pl.col(_COL_DROP_ZERO_MODERN_GREEK)
            .list.sum()
            .cast(pl.Int32)
            .alias(COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS),
            pl.col(_COL_DROP_LOW_MODERN_GREEK_RATIO)
            .list.sum()
            .cast(pl.Int32)
            .alias(COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO),
            pl.col(_COL_DROP_DUPE).list.sum().cast(pl.Int32).alias(COL_TEXT_UNITS_DROPPED_DUPE),
            pl.col(_COL_DROP_CONCATENATED_WORDS)
            .list.sum()
            .cast(pl.Int32)
            .alias(COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS),
            pl.col("_kept_i8").list.sum().cast(pl.Int32).alias(COL_TEXT_UNITS_KEPT),
            (pl.col(_COL_DROP_ZERO_MODERN_GREEK).list.sum() > 0).alias(
                COL_FILTER_ZERO_MODERN_GREEK_MODIFIED
            ),
            (pl.col(_COL_DROP_LOW_MODERN_GREEK_RATIO).list.sum() > 0).alias(
                COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED
            ),
            (pl.col(_COL_DROP_DUPE).list.sum() > 0).alias(COL_FILTER_DEDUP_MODIFIED),
            (pl.col(_COL_DROP_CONCATENATED_WORDS).list.sum() > 0).alias(
                COL_FILTER_CONCATENATED_WORDS_MODIFIED
            ),
            # gather kept text units via boolean-mask indices, then join
            pl.col(COL_TEXT_UNIT_TEXT)
            .list.gather(
                pl.col("_kept_i8")
                .list.eval(
                    pl.when(pl.element() == 1).then(pl.int_range(pl.len())).otherwise(pl.lit(None))
                )
                .list.drop_nulls()
            )
            .list.join("\n")
            .alias(COL_CONTENT_PREPROCESSED_FILTERED),
        )
        .drop("_kept_i8")
    )


def _aggregate_text_units(
    lf: pl.LazyFrame,
    *,
    run_filter_zero_modern_greek: bool,
    run_filter_low_modern_greek_ratio: bool,
    run_filter_dedup: bool,
    run_filter_concatenated_words: bool,
) -> pl.LazyFrame:
    return (
        lf.pipe(
            _step(
                _apply_filter_zero_modern_greek,
                run_filter_zero_modern_greek,
                _COL_DROP_ZERO_MODERN_GREEK,
            )
        )
        .pipe(
            _step(
                _apply_filter_low_modern_greek_ratio,
                run_filter_low_modern_greek_ratio,
                _COL_DROP_LOW_MODERN_GREEK_RATIO,
            )
        )
        .pipe(_step(_apply_filter_dedup, run_filter_dedup, _COL_DROP_DUPE))
        .pipe(
            _step(
                _apply_filter_concatenated_words,
                run_filter_concatenated_words,
                _COL_DROP_CONCATENATED_WORDS,
            )
        )
        .pipe(_aggregate)
    )


# --- Step 6: flag documents with only one kept text unit ---


def _flag_single_text_unit_docs(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Flag documents with ≤1 kept text unit — stubs, redirects, and isolated section headers.
    The flag is recorded in the stats schema before the document is dropped so the count
    is visible in pipeline reporting.
    """
    return lf.with_columns(
        (pl.col(COL_TEXT_UNITS_KEPT) <= 1).alias(COL_DOCS_DROPPED_SINGLE_TEXT_UNIT)
    )


# --- Step 7: flag modified documents ---


def _add_filter_modified_flag(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Mark a document as modified if any filter step dropped at least one text unit,
    or if the document itself was flagged for having ≤1 kept text unit.
    Derived from the per-step flags rather than string comparison — the rejoined text
    uses sentence boundaries as separators, which differ from the sanitized content's
    original newlines and would produce false positives.
    """
    return lf.with_columns(
        (
            pl.col(COL_FILTER_ZERO_MODERN_GREEK_MODIFIED)
            | pl.col(COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED)
            | pl.col(COL_FILTER_DEDUP_MODIFIED)
            | pl.col(COL_FILTER_CONCATENATED_WORDS_MODIFIED)
            | pl.col(COL_DOCS_DROPPED_SINGLE_TEXT_UNIT)
        ).alias(COL_CONTENT_FILTER_MODIFIED)
    )


# --- Step 8: compute document-level Modern Greek character ratio ---


def _add_modern_greek_char_ratio(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Compute the document-level Modern Greek character ratio: Modern Greek alpha chars / all alpha chars.
    Modern Greek covers Basic Greek (Ͱ–Ͽ) and Extended Greek (ἀ–῿) Unicode blocks.
    Alpha covers all Unicode letters (\\p{L}). Denominator clamped to 1.0 to avoid division by zero.
    """
    modern_greek_chars = r"[Ͱ-Ͽἀ-῿]"
    alpha_chars = r"\p{L}"

    greek = (
        pl.col(COL_CONTENT_PREPROCESSED_FILTERED)
        .str.count_matches(modern_greek_chars)
        .cast(pl.Float64)
    )
    alpha = (
        pl.col(COL_CONTENT_PREPROCESSED_FILTERED).str.count_matches(alpha_chars).cast(pl.Float64)
    )

    return lf.with_columns(
        pl.when(alpha > 0)
        .then(greek / alpha)
        .otherwise(pl.lit(0.0))
        .alias(COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO)
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_filtered_frame(
    lf_text_units: pl.LazyFrame,
    content_filtered_dir: Path,
    documents_dir: Path,
    run_id: str,
    *,
    run_filter_zero_modern_greek: bool = True,
    run_filter_low_modern_greek_ratio: bool = True,
    run_filter_dedup: bool = True,
    run_filter_concatenated_words: bool = True,
    run_filter_single_text_unit: bool = True,
) -> None:
    """
    Apply per-text-unit quality filters and aggregate to document level.

    Filter steps (each operating on List[...] columns, one row per document):
    1. Drop text units with zero Modern Greek alpha characters
    2. Drop text units with Modern Greek ratio < 30% of all alpha characters
    3. Drop case-folded duplicate text units within each document
    4. Drop text units with a pure-Modern-Greek token longer than 25 characters
    5. Flag documents with ≤1 kept text unit (stubs / redirects)
    """
    _all_cols = list(dict.fromkeys(list(_CONTENT_SCHEMA) + list(_STATS_SCHEMA)))
    lf_all = (
        _aggregate_text_units(
            lf_text_units,
            run_filter_zero_modern_greek=run_filter_zero_modern_greek,
            run_filter_low_modern_greek_ratio=run_filter_low_modern_greek_ratio,
            run_filter_dedup=run_filter_dedup,
            run_filter_concatenated_words=run_filter_concatenated_words,
        )
        .pipe(_flag_single_text_unit_docs)
        .pipe(_add_filter_modified_flag)
        .pipe(_add_modern_greek_char_ratio)
        .select(_all_cols)
    )

    table_path = sink_lazy(
        lf_all,
        content_filtered_dir,
        run_id,
        "Document Filter Pipeline: text unit filtering & document aggregation",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    lf_all_sunk = load_frame(content_filtered_dir, run_id)

    documents_table_path = join_and_sink_atomic(
        documents_dir,
        run_id,
        lf_all_sunk.select(_STATS_SCHEMA.keys()),
        "Document Filter Pipeline: text unit stats",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    if run_filter_single_text_unit:
        delete_delta_rows(
            content_filtered_dir,
            run_id,
            f"{COL_DOCS_DROPPED_SINGLE_TEXT_UNIT} = true",
            "Document Filter Pipeline: drop single-text-unit documents",
        )

    lf_content_sunk = load_frame(content_filtered_dir, run_id)

    text_units_total_original = (
        lf_text_units.select(pl.col(COL_TEXT_UNIT_INDEX).list.len().sum()).collect().item()
    )
    docs_total_original, docs_total_modified = (
        lf_content_sunk.select(
            pl.len().alias("total"),
            pl.col(COL_CONTENT_FILTER_MODIFIED).sum().alias("modified"),
        )
        .collect()
        .row(0)
    )

    section(
        "Document Filter Pipeline",
        {
            "run_filter_zero_modern_greek": run_filter_zero_modern_greek,
            "run_filter_low_modern_greek_ratio": run_filter_low_modern_greek_ratio,
            "run_filter_dedup": run_filter_dedup,
            "run_filter_concatenated_words": run_filter_concatenated_words,
            "run_filter_single_text_unit": run_filter_single_text_unit,
            "table_path": str(table_path),
            "documents_table_path": str(documents_table_path),
            "text_units_total_original": text_units_total_original,
            "docs_total_original": docs_total_original,
            "docs_total_modified": docs_total_modified,
        },
    )
