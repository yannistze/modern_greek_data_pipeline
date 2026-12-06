"""
Modern Greek Wiktionary pipeline: dump download, wikitext extraction, and acronym dictionary.

Steps
-----
download_dump()       — stream the latest bz2 XML dump from dumps.wikimedia.org to disk
dump_to_jsonl()       — parse the dump into title/wikitext JSONL via mwxml
extract_acronym_dict() — build an acronym → dotted-form lookup table from the JSONL
"""

from __future__ import annotations

import json
from pathlib import Path

import humanize
import mwtypes.files
import mwxml
import polars as pl
import requests
from tqdm.auto import tqdm

from lib.display import section

# =============================================================================
# § 1  Constants
# =============================================================================

_DUMP_URL = "https://dumps.wikimedia.org/{lang}wiktionary/latest/{lang}wiktionary-latest-pages-articles.xml.bz2"
_DUMP_CHUNK_SIZE = 24 * 1024 * 1024  # 24 MB streaming chunks
_JSONL_WRITE_BATCH = 10_000  # pages buffered before flushing to disk


# =============================================================================
# § 2  Dump download
# =============================================================================


def download_dump(wiktionary_dir: Path | str, lang: str = "el") -> Path:
    """
    Download the latest Wiktionary bz2 XML dump into ``wiktionary_dir``.

    Args:
        wiktionary_dir: Directory to save the dump file.
        lang: BCP-47 language code (e.g. ``"el"``).

    Returns:
        Path to the downloaded ``.xml.bz2`` file.
    """
    wiktionary_dir = Path(wiktionary_dir)
    out_path = wiktionary_dir / f"{lang}_wiktionary.xml.bz2"

    url = _DUMP_URL.format(lang=lang)
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0)) or None

    with (
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Download") as bar,
        out_path.open("wb") as f,
    ):
        for chunk in response.iter_content(_DUMP_CHUNK_SIZE):
            f.write(chunk)
            bar.update(len(chunk))

    section(
        "Dump Downloaded",
        {"path": str(out_path), "file_size": humanize.naturalsize(out_path.stat().st_size)},
    )
    return out_path


# =============================================================================
# § 3  Wikitext extraction
# =============================================================================


def dump_to_jsonl(dump_path: Path | str) -> Path:
    """
    Convert a Wiktionary bz2 XML dump to JSONL (``title``, ``wikitext``).

    Output is written alongside the dump file with a ``.jsonl`` extension.

    Args:
        dump_path: Path to the ``.xml.bz2`` dump file.

    Returns:
        Path to the written ``.jsonl`` file.
    """
    dump_path = Path(dump_path)
    out_path = dump_path.with_suffix("").with_suffix(".jsonl")

    count = 0
    buf: list[str] = []
    with (
        tqdm(unit="page", desc="Converting pages") as bar,
        out_path.open("w", encoding="utf-8") as f,
    ):
        for page in mwxml.Dump.from_file(mwtypes.files.reader(dump_path)):
            if page.namespace != 0:
                continue
            title = page.title or ""
            for revision in page:
                wikitext = revision.text or ""
                break
            buf.append(json.dumps({"title": title, "wikitext": wikitext}, ensure_ascii=False))
            count += 1
            bar.update(1)
            if len(buf) >= _JSONL_WRITE_BATCH:
                f.write("\n".join(buf) + "\n")
                buf.clear()
        if buf:
            f.write("\n".join(buf) + "\n")

    section("Dump Converted", {"path": str(out_path), "entries": f"{count:,}"})
    return out_path


# =============================================================================
# § 4  Acronym dictionary
# =============================================================================

# Pass 0 — title is already in dotted form (e.g. Α.Ε.Ι., Η.Π.Α.)
# Pass 1 — derived dotted candidate (Α.Ε.Κ.) found literally in wikitext
# Pass 2 — explicit dotted form in bold on the {{συντομομορφή}} line: '''ΠΑ.ΣΟ.Κ.'''
# Pass 3 — single bold Greek letters from etymology line, accent-stripped, verified
# Pass 4 — multi-letter bold groups from etymology line joined with dots: '''ΕΛ'''+'''ΤΑ''' → ΕΛ.ΤΑ.

# Accent stripping map — Rust regex lacks \p{Mn} so we strip explicitly
_ACCENT_MAP = {
    "Ά": "Α",
    "Έ": "Ε",
    "Ή": "Η",
    "Ί": "Ι",
    "Ό": "Ο",
    "Ύ": "Υ",
    "Ώ": "Ω",
    "Ϊ": "Ι",
    "Ϋ": "Υ",
}


def _add_dotted_candidate(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Derive naive dotted form from title: ΑΕΚ → Α.Ε.Κ. Baseline for passes 1 and 3."""
    _RE = r"([Α-ΩΆ-Ώ])"
    return lf.with_columns(pl.col("title").str.replace_all(_RE, "${1}.").alias("_candidate"))


def _pass0_title_already_dotted(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Pass 0: title is already dotted (e.g. Α.Ε.Ι.) — normalise trailing dot and use directly."""
    _RE = r"^[Α-ΩΆ-Ώ](\.[Α-ΩΆ-Ώ])+\.?$"
    return lf.with_columns(
        pl.when(pl.col("title").str.contains(_RE))
        .then(pl.col("title").str.strip_chars_end(".") + ".")
        .otherwise(None)
        .alias("_pass0")
    )


def _pass1_candidate_in_wikitext(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Pass 1: derived candidate (Α.Ε.Κ.) found literally in wikitext."""
    return lf.with_columns(
        pl.when(pl.col("wikitext").str.contains(pl.col("_candidate"), literal=True))
        .then(pl.col("_candidate"))
        .otherwise(None)
        .alias("_pass1")
    )


def _pass2_synto_bold(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Pass 2: explicit dotted form in bold on the {{συντομομορφή}} line (e.g. '''ΠΑ.ΣΟ.Κ.''')."""
    _RE = r"===\{\{συντομομορφή[^\}]*\}\}===\n(?:'''\{\{PAGENAME\}\}'''\s+)?'''([Α-ΩΆ-Ώα-ωά-ώ][Α-ΩΆ-Ώα-ωά-ώ.]+\.)'''"
    return lf.with_columns(pl.col("wikitext").str.extract(_RE, 1).alias("_pass2"))


def _pass3_single_bold_letters(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Pass 3: single bold letters from etymology line, accent-stripped, verified against title.

    Extracts '''Ο''', '''Τ''', '''Ε''' → Ο.Τ.Ε. then accepts only if it equals
    _candidate, preventing false positives from stray bold letters.
    """
    _RE_ETYM = r"'''\{\{PAGENAME\}\}'''\s*<([^\n]+)"
    _RE_BOLD = r"'''[Α-ΩΆ-Ώ]'''"
    return (
        lf.with_columns(
            pl.col("wikitext")
            .str.extract(_RE_ETYM, 1)
            .str.extract_all(_RE_BOLD)
            .list.eval(
                pl.element()
                .str.strip_chars("'")
                .str.replace_many(list(_ACCENT_MAP.keys()), list(_ACCENT_MAP.values()))
            )
            .alias("_pass3_letters")
        )
        .with_columns(
            pl.when(pl.col("_pass3_letters").list.len() > 0)
            .then(pl.col("_pass3_letters").list.join(".") + ".")
            .otherwise(None)
            .alias("_pass3_raw")
        )
        .with_columns(
            pl.when(pl.col("_pass3_raw") == pl.col("_candidate"))
            .then(pl.col("_pass3_raw"))
            .otherwise(None)
            .alias("_pass3")
        )
    )


def _pass4_multi_bold_groups(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Pass 4: multi-letter bold groups from etymology line joined with dots.

    Extracts '''ΕΛ''', '''ΤΑ''' → ΕΛ.ΤΑ. for syllabic acronyms where no
    single-letter bold pattern or explicit dotted form exists in the wikitext.
    """
    _RE_ETYM = r"'''\{\{PAGENAME\}\}'''\s*<([^\n]+)"
    _RE_BOLD = r"'''[Α-ΩΆ-Ώ]{2,}'''"
    return lf.with_columns(
        pl.col("wikitext")
        .str.extract(_RE_ETYM, 1)
        .str.extract_all(_RE_BOLD)
        .list.eval(pl.element().str.strip_chars("'"))
        .alias("_pass4_groups")
    ).with_columns(
        pl.when(pl.col("_pass4_groups").list.len() > 0)
        .then(pl.col("_pass4_groups").list.join(".") + ".")
        .otherwise(None)
        .alias("_pass4")
    )


def extract_acronym_dict(wikitext_path: Path | str) -> Path:
    """
    Build an acronym → dotted-form lookup table and write to JSONL.

    Applies five passes in order via ``pipe``, taking the first non-null per entry.
    See the ``_pass*`` helpers above for each pass's strategy.

    Output is written alongside the wikitext file as ``*_acronym_dict.jsonl``.

    Args:
        wikitext_path: Path to the ``.jsonl`` wikitext file.

    Returns:
        Path to the written JSONL file.
    """
    _RE_TITLE = r"^[Α-ΩΆ-Ώ]+$"
    _RE_TITLE_DOTTED = r"^[Α-ΩΆ-Ώ](\.[Α-ΩΆ-Ώ])+\.?$"

    wikitext_path = Path(wikitext_path)
    out_path = wikitext_path.with_stem(wikitext_path.stem + "_acronym_dict")

    lf = (
        pl.scan_ndjson(wikitext_path)
        .filter(
            pl.col("title").str.contains(_RE_TITLE) | pl.col("title").str.contains(_RE_TITLE_DOTTED)
        )
        .pipe(_add_dotted_candidate)
        .pipe(_pass0_title_already_dotted)
        .pipe(_pass1_candidate_in_wikitext)
        .pipe(_pass2_synto_bold)
        .pipe(_pass3_single_bold_letters)
        .pipe(_pass4_multi_bold_groups)
        .with_columns(
            pl.coalesce(["_pass0", "_pass1", "_pass2", "_pass3", "_pass4"]).alias("dotted")
        )
        .select(pl.col("title").alias("acronym"), "dotted")
    )

    lf.sink_ndjson(out_path)

    stats = (
        pl.scan_ndjson(out_path)
        .select(
            [
                pl.len().alias("entries"),
                pl.col("dotted").is_not_null().sum().alias("with_dotted"),
                pl.col("dotted").is_null().sum().alias("null"),
            ]
        )
        .collect()
        .row(0, named=True)
    )

    section(
        "Acronym Dictionary",
        {
            "entries": f"{stats['entries']:,}",
            "with_dotted": f"{stats['with_dotted']:,}",
            "null": f"{stats['null']:,}",
            "path": str(out_path),
        },
    )
    return out_path
