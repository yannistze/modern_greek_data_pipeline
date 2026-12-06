from __future__ import annotations

from pathlib import Path

import polars as pl

from lib.constants import (
    COL_CONTENT,
    COL_CONTENT_PREPROCESSED_SANITIZED,
    COL_CONTENT_SANITIZE_MODIFIED,
    COL_DETECTED_LANGUAGE,
    COL_DOCUMENT_HASH,
    COL_HASH_PREFIX_PARTITION,
    COL_SANITIZE_BLOCK_HTML_MODIFIED,
    COL_SANITIZE_EMOTICONS_MODIFIED,
    COL_SANITIZE_GARBAGE_CHARS_MODIFIED,
    COL_SANITIZE_INLINE_HTML_MODIFIED,
    COL_SANITIZE_LATEX_MODIFIED,
    COL_SANITIZE_PII_MODIFIED,
    COL_SANITIZE_WHITESPACE_MODIFIED,
)
from lib.display import section
from lib.io_utils import join_and_sink_atomic, sink_lazy
from lib.loaders import load_frame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Replacement tokens used by _replace_pii_and_noise.
_REPLACE_URL: str = "<URL>"
_REPLACE_EMAIL: str = "<EMAIL>"
_REPLACE_PHONE: str = "<PHONE>"
_REPLACE_IP: str = "<IP>"
_REPLACE_FILEPATH: str = "<FILE_PATH>"
_REPLACE_CURRENCY: str = "<CUR>"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# hash_prefix_partition           — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex               — document identifier
# content_preprocessed_sanitized  — cleaned content
# content_sanitize_modified       — True if any sanitization step changed the content
# ---------------------------------------------------------------------------
_DOCUMENT_SCHEMA = {
    COL_HASH_PREFIX_PARTITION: pl.Int32,
    COL_DOCUMENT_HASH: pl.String,
    COL_CONTENT_PREPROCESSED_SANITIZED: pl.String,
    COL_CONTENT_SANITIZE_MODIFIED: pl.Boolean,
}

# ---------------------------------------------------------------------------
# Flags schema  (joined into documents/)
# hash_prefix_partition           — first 2 hex chars of document_hash_hex as integer (0–255)
# document_hash_hex               — document identifier
# content_sanitize_modified       — True if any sanitization step changed the content
# sanitize_block_html_modified    — True if block-level HTML removal changed the content
# sanitize_inline_html_modified   — True if inline HTML stripping changed the content
# sanitize_whitespace_modified    — True if whitespace normalisation changed the content
# sanitize_pii_modified           — True if PII/noise replacement changed the content
# sanitize_garbage_chars_modified — True if garbage char removal changed the content
# sanitize_latex_modified         — True if LaTeX/math markup removal changed the content
# sanitize_emoticons_modified     — True if emoticon/emoji removal changed the content
# ---------------------------------------------------------------------------
_FLAGS_SCHEMA = [
    COL_HASH_PREFIX_PARTITION,
    COL_DOCUMENT_HASH,
    COL_CONTENT_SANITIZE_MODIFIED,
    COL_SANITIZE_BLOCK_HTML_MODIFIED,
    COL_SANITIZE_INLINE_HTML_MODIFIED,
    COL_SANITIZE_WHITESPACE_MODIFIED,
    COL_SANITIZE_PII_MODIFIED,
    COL_SANITIZE_GARBAGE_CHARS_MODIFIED,
    COL_SANITIZE_LATEX_MODIFIED,
    COL_SANITIZE_EMOTICONS_MODIFIED,
]

# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

# --- Step 1: Modern Greek language filter ---


def _filter_modern_greek(lf: pl.LazyFrame, lf_docs: pl.LazyFrame) -> tuple[pl.LazyFrame, int]:
    """Drop non-Modern-Greek documents via a semi join against the documents table."""
    el_hashes_lf = lf_docs.filter(pl.col(COL_DETECTED_LANGUAGE) == "el").select(COL_DOCUMENT_HASH)
    lf_filtered = lf.join(el_hashes_lf, on=COL_DOCUMENT_HASH, how="semi")
    count = lf_filtered.select(pl.len()).collect().item()
    return lf_filtered, count


# --- Step 2: control character & replacement character removal ---


def _strip_garbage_chars(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Remove garbage characters that cannot appear in clean body text.
    Covers C0 control chars (excluding \\t \\n \\r), DEL (\\x7f), C1 control chars
    (\\x80–\\x9f, often Windows-1252 misread as Unicode), and U+FFFD (the Unicode
    replacement character introduced by errors='replace' decoding in Common Crawl WARC parsing).
    """
    garbage = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f\u{fffd}]"
    transformed = pl.col(COL_CONTENT_PREPROCESSED_SANITIZED).str.replace_all(garbage, " ")
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_GARBAGE_CHARS_MODIFIED
        ),
    )


# --- Step 3: block-level HTML removal ---


def _strip_block_level_html(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Remove block-level HTML elements, dropping their inner content entirely.
    Targets <script>, <style>, <noscript>, <iframe>, <svg>, <canvas> — tags
    whose content is never meaningful body text.
    """
    script = r"(?i)<script[\s\S]*?</script>"
    style = r"(?i)<style[\s\S]*?</style>"
    noscript = r"(?i)<noscript[\s\S]*?</noscript>"
    iframe = r"(?i)<iframe[\s\S]*?</iframe>"
    svg = r"(?i)<svg[\s\S]*?</svg>"
    canvas = r"(?i)<canvas[\s\S]*?</canvas>"
    transformed = (
        pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)
        .str.replace_all(script, " ")
        .str.replace_all(style, " ")
        .str.replace_all(noscript, " ")
        .str.replace_all(iframe, " ")
        .str.replace_all(svg, " ")
        .str.replace_all(canvas, " ")
    )
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_BLOCK_HTML_MODIFIED
        ),
    )


# --- Step 4: LaTeX / MediaWiki math markup removal ---


def _strip_latex(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Remove LaTeX / MediaWiki math markup produced by wikitext rendering.
    Runs after block HTML removal (so <script>/<style> noise is gone) but before
    inline HTML stripping, so that <math> tags still wrap the LaTeX content —
    after this step <math> contains only whitespace, and the inline HTML step
    then removes the empty shell.

    Three passes in order:
    - \\displaystyle{...} blocks  (outermost display-math wrapper)
    - Bare {\\cmd ...} blocks     (inner commands like \\frac, \\sqrt)
    - Runs of whitespace ≥2      (collapse gaps left by removed blocks)
    """
    display_block = r"\{\s*\\displaystyle[^}]*(?:\{[^}]*\}[^}]*)?\}"
    inline_block = r"\{\\[^{}]*(?:\{[^{}]*\}[^{}]*)?\}"
    leftover_ws = r"(?:\s{2,}|\s*\n\s*){2,}"
    transformed = (
        pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)
        .str.replace_all(display_block, " ")
        .str.replace_all(inline_block, " ")
        .str.replace_all(leftover_ws, " ")
    )
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_LATEX_MODIFIED
        ),
    )


# --- Step 5: inline HTML stripping ---


def _strip_inline_html(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Strip inline HTML — remove tags but preserve their text content.
    HTML comments (<!-- ... -->) are removed first, then all remaining tags
    (including <math> shells left empty by the preceding LaTeX step).
    """
    comment = r"<!--[\s\S]*?-->"
    tag = r"<[^>]+>"
    transformed = (
        pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)
        .str.replace_all(comment, " ")
        .str.replace_all(tag, " ")
    )
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_INLINE_HTML_MODIFIED
        ),
    )


# --- Step 6: emoticon / emoji removal ---


def _strip_emoticons(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Remove emoticons and emoji from document content.

    Runs before whitespace normalisation so space-replacements are collapsed.
    Covers Unicode emoji / pictographs: Emoji_Presentation + keycap sequences,
    skin-tone modifiers, ZWJ sequences, regional indicators, enclosing marks.
    """
    # Unicode emoji block — covers emoticons, symbols, pictographs, transport,
    # flags, supplemental symbols, skin-tone modifiers, ZWJ, variation selectors
    unicode_emoji = (
        r"[\U0001F600-\U0001F64F"  # emoticons
        r"\U0001F300-\U0001F5FF"  # misc symbols & pictographs
        r"\U0001F680-\U0001F6FF"  # transport & map
        r"\U0001F700-\U0001F77F"  # alchemical
        r"\U0001F780-\U0001F7FF"  # geometric shapes extended
        r"\U0001F800-\U0001F8FF"  # supplemental arrows-c
        r"\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
        r"\U0001FA00-\U0001FA6F"  # chess symbols
        r"\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-a
        r"\U00002702-\U000027B0"  # dingbats
        r"\U000024C2-\U0001F251"  # enclosed chars
        r"︀-️"  # variation selectors
        r"‍"  # ZWJ
        r"⃣"  # combining enclosing keycap
        r"\U0001F1E0-\U0001F1FF"  # regional indicator symbols (flags)
        r"]+"
    )
    transformed = pl.col(COL_CONTENT_PREPROCESSED_SANITIZED).str.replace_all(unicode_emoji, " ")
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_EMOTICONS_MODIFIED
        ),
    )


# --- Step 7: whitespace normalisation ---


def _normalize_whitespace(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Normalise whitespace throughout the document:
    - \\r\\n, \\r, \\v → \\n  (unify line endings)
    - runs of non-newline whitespace → single space  (collapse horizontal space)
    - leading/trailing whitespace stripped from the whole document
    """
    linebreaks = r"(\r\n|[\v])+|\r"
    multi_whitespace = r"[^\S\n]+"
    transformed = (
        pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)
        .str.replace_all(linebreaks, "\n")
        .str.replace_all(multi_whitespace, " ")
        .str.strip_chars()
    )
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_WHITESPACE_MODIFIED
        ),
    )


# --- Step 8: PII & noise replacement ---


def _replace_pii_and_noise(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Replace PII and noisy tokens with typed placeholders.

    - URLs: explicit schemes (https/ftp/file/…) or bare www. → <URL>
    - Emails → <EMAIL>
    - Modern Greek phones (10-digit mobile 69x or landline 2x, optional +30/0030 prefix,
      separators allowed between digit groups) → <PHONE>.  Groups $1/$2 capture
      leading/trailing boundary chars and are restored in the replacement.
    - IPv4 addresses → <IP>.  Known limitation: version strings like "1.2.3.4"
      also match — unavoidable without lookahead.  Rare in Modern Greek body text.
    - File paths (relative ~/../, absolute /a/b, Windows C:\\) → <FILE_PATH>.
      Absolute pattern requires at least one non-digit char per segment to avoid
      false matches on numeric URL paths like /section/123.  Groups $1/$3 are
      leading/trailing boundary chars restored in the replacement.
    - Currency symbols → <CUR>
    """
    url = r"(?:(?:https?|ftp|file|chrome|mailto|tel|javascript|data)://|www\.|//)\S+"
    email = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    phone = r"(^|[\s,;(])(?:\+30|0030)?[\s.-]?(?:69\d(?:[\s.-]?\d){7}|2\d(?:[\s.-]?\d){8})($|[\s,;.)\]])"
    ip = r"\b(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?:\.(?:25[0-5]|2[0-4]\d|[01]?\d\d?)){3}\b"
    path_rel = r"(^|[\s])((?:~|\.\.?)(?:/[\w.@+-]+)+)([\s]|$)"
    path_abs = r"(^|[\s])((?:/[\w.@+-]*[a-zA-Z_@.+-][\w.@+-]*){2,})([\s]|$)"
    path_win = r"(^|[\s])([A-Za-z]:\\(?:[\w.@+-]+\\)*[\w.@+-]+)([\s]|$)"
    currency = r"[$€£₤¥₹₽¢₩₪₺₦₴₸฿₫₭₲₱₡₵₾]"
    transformed = (
        pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)
        .str.replace_all(url, _REPLACE_URL)
        .str.replace_all(email, _REPLACE_EMAIL)
        .str.replace_all(phone, rf"$1{_REPLACE_PHONE}$2")
        .str.replace_all(ip, _REPLACE_IP)
        .str.replace_all(path_rel, rf"$1{_REPLACE_FILEPATH}$3")
        .str.replace_all(path_abs, rf"$1{_REPLACE_FILEPATH}$3")
        .str.replace_all(path_win, rf"$1{_REPLACE_FILEPATH}$3")
        .str.replace_all(currency, _REPLACE_CURRENCY)
    )
    return lf.with_columns(
        transformed.alias(COL_CONTENT_PREPROCESSED_SANITIZED),
        (transformed != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
            COL_SANITIZE_PII_MODIFIED
        ),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _step(
    fn: object,
    enabled: bool,
    flag_col: str,
) -> object:
    """Return fn when enabled, otherwise a no-op that sets flag_col to False."""
    return fn if enabled else lambda lf: lf.with_columns(pl.lit(False).alias(flag_col))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_sanitized_frame(
    lf: pl.LazyFrame,
    documents_dir: Path,
    content_sanitized_dir: Path,
    run_id: str,
    *,
    run_modern_greek_filter: bool = True,
    run_strip_garbage_chars: bool = True,
    run_strip_block_html: bool = True,
    run_strip_inline_html: bool = True,
    run_normalize_whitespace: bool = True,
    run_replace_pii_and_noise: bool = True,
    run_strip_latex: bool = True,
    run_strip_emoticons: bool = True,
) -> None:
    """
    Filter to Modern Greek documents, apply sanitization steps, and write two Delta tables:
    - checkpoint_sanitized_dir: sanitized content + per-step modification flags
    - documents_dir: modification flags joined back into the documents table
    """
    if run_modern_greek_filter:
        lf_modern_greek, docs_modern_greek = _filter_modern_greek(
            lf, load_frame(documents_dir, run_id)
        )
    else:
        lf_modern_greek = lf
        docs_modern_greek = lf.select(pl.len()).collect().item()

    lf_final = (
        lf_modern_greek.with_columns(pl.col(COL_CONTENT).alias(COL_CONTENT_PREPROCESSED_SANITIZED))
        .pipe(
            _step(
                _strip_garbage_chars, run_strip_garbage_chars, COL_SANITIZE_GARBAGE_CHARS_MODIFIED
            )
        )
        .pipe(
            _step(_strip_block_level_html, run_strip_block_html, COL_SANITIZE_BLOCK_HTML_MODIFIED)
        )
        .pipe(_step(_strip_latex, run_strip_latex, COL_SANITIZE_LATEX_MODIFIED))
        .pipe(_step(_strip_inline_html, run_strip_inline_html, COL_SANITIZE_INLINE_HTML_MODIFIED))
        .pipe(_step(_strip_emoticons, run_strip_emoticons, COL_SANITIZE_EMOTICONS_MODIFIED))
        .pipe(
            _step(_normalize_whitespace, run_normalize_whitespace, COL_SANITIZE_WHITESPACE_MODIFIED)
        )
        .pipe(_step(_replace_pii_and_noise, run_replace_pii_and_noise, COL_SANITIZE_PII_MODIFIED))
        .with_columns(
            (pl.col(COL_CONTENT) != pl.col(COL_CONTENT_PREPROCESSED_SANITIZED)).alias(
                COL_CONTENT_SANITIZE_MODIFIED
            )
        )
    )

    checkpoint_cols = list(_DOCUMENT_SCHEMA.keys()) + [
        c for c in _FLAGS_SCHEMA if c not in _DOCUMENT_SCHEMA
    ]
    table_path = sink_lazy(
        lf_final.select(checkpoint_cols),
        content_sanitized_dir,
        run_id,
        "Document Sanitization Pipeline: sanitized documents and flags",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    lf_sunk = load_frame(content_sanitized_dir, run_id)

    documents_table_path = join_and_sink_atomic(
        documents_dir,
        run_id,
        lf_sunk.select(_FLAGS_SCHEMA),
        "Document Sanitization Pipeline: documents flags",
        sort_by=[COL_HASH_PREFIX_PARTITION, COL_DOCUMENT_HASH],
    )

    section(
        "Document Sanitization Pipeline",
        {
            "run_modern_greek_filter": run_modern_greek_filter,
            "run_strip_garbage_chars": run_strip_garbage_chars,
            "run_strip_block_html": run_strip_block_html,
            "run_strip_inline_html": run_strip_inline_html,
            "run_normalize_whitespace": run_normalize_whitespace,
            "run_replace_pii_and_noise": run_replace_pii_and_noise,
            "run_strip_latex": run_strip_latex,
            "run_strip_emoticons": run_strip_emoticons,
            "table_path": str(table_path),
            "documents_table_path": str(documents_table_path),
            "docs_total_original": lf.select(pl.len()).collect().item(),
            "docs_total_processed": lf_sunk.select(pl.len()).collect().item(),
            "docs_modern_greek": docs_modern_greek,
        },
    )
