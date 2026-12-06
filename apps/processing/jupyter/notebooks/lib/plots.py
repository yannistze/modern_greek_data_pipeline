from collections.abc import Sequence
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from lib.constants import (
    COL_CHAR_COUNT,
    COL_CONTENT_FILTER_MODIFIED,
    COL_CONTENT_SANITIZE_MODIFIED,
    COL_DETECTED_LANGUAGE,
    COL_DOCS_DROPPED_SINGLE_TEXT_UNIT,
    COL_DOCUMENT_HASH,
    COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO,
    COL_DOMAIN,
    COL_FILTER_CONCATENATED_WORDS_MODIFIED,
    COL_FILTER_DEDUP_MODIFIED,
    COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED,
    COL_FILTER_ZERO_MODERN_GREEK_MODIFIED,
    COL_LANGUAGE_PROB_EL,
    COL_NON_WS_CHAR_COUNT,
    COL_SANITIZE_BLOCK_HTML_MODIFIED,
    COL_SANITIZE_EMOTICONS_MODIFIED,
    COL_SANITIZE_GARBAGE_CHARS_MODIFIED,
    COL_SANITIZE_INLINE_HTML_MODIFIED,
    COL_SANITIZE_LATEX_MODIFIED,
    COL_SANITIZE_PII_MODIFIED,
    COL_SANITIZE_WHITESPACE_MODIFIED,
    COL_SPECIAL_CHAR_COUNT,
    COL_SPECIAL_CHAR_PCT,
    COL_TEXT_UNIT_AVG_TOKENS,
    COL_TEXT_UNIT_COUNT,
    COL_TEXT_UNIT_STOP_WORD_RATIO,
    COL_TEXT_UNIT_TOKEN_COUNT,
    COL_TEXT_UNIT_TOTAL_TOKENS,
    COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS,
    COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS,
    COL_TEXT_UNITS_DROPPED_DUPE,
    COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO,
    COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS,
    COL_TEXT_UNITS_KEPT,
    COL_TEXT_UNITS_TOTAL,
)
from lib.io_utils import ensure_dirs

# ---------------------------------------------------------------------------
# Colour palette — single source of truth
# ---------------------------------------------------------------------------

# Darkmint sequential scale (dark navy → pale mint)
_DARKMINT = px.colors.sequential.Darkmint

# Histogram / chart bars
_C_BAR = _DARKMINT[-1]  # deep teal-navy — single-color bars
_C_MID = _DARKMINT[3]  # mid teal — second series in subplots

# Semantic: good / bad outcome (kept, unchanged, median / dropped, modified, mean)
_COLOR_GOOD = "#27AE60"
_COLOR_BAD = "#C0392B"

# Reference lines
_LINE_MEAN = _COLOR_BAD
_LINE_MEDIAN = _COLOR_GOOD

# Semantic: language donut
_MODERN_GREEK_BLUE = _DARKMINT[-1]
_ENGLISH_AMBER = _DARKMINT[3]

# Modified flags: true = modified, false = unchanged
_TRUE_COLOR = _COLOR_BAD
_FALSE_COLOR = _COLOR_GOOD

# Drop reason bars (gradient dark → mid)
_DROP_COLORS = [_DARKMINT[6], _DARKMINT[5], _DARKMINT[4], _DARKMINT[3]]

# Sanitize step flag labels (document content cleaning)
_SANITIZE_FLAG_LABELS = {
    COL_SANITIZE_BLOCK_HTML_MODIFIED: "Block HTML",
    COL_SANITIZE_LATEX_MODIFIED: "LaTeX / math",
    COL_SANITIZE_INLINE_HTML_MODIFIED: "Inline HTML",
    COL_SANITIZE_WHITESPACE_MODIFIED: "Whitespace",
    COL_SANITIZE_PII_MODIFIED: "PII & noise",
    COL_SANITIZE_EMOTICONS_MODIFIED: "Emoticons",
    COL_SANITIZE_GARBAGE_CHARS_MODIFIED: "Garbage chars",
    COL_CONTENT_SANITIZE_MODIFIED: "Sanitized (overall)",
}

# Filter step flag labels (text-unit quality and document-level drops)
_FILTER_FLAG_LABELS = {
    COL_FILTER_ZERO_MODERN_GREEK_MODIFIED: "Zero Modern Greek",
    COL_FILTER_LOW_MODERN_GREEK_RATIO_MODIFIED: "Low Modern Greek ratio",
    COL_FILTER_DEDUP_MODIFIED: "Dedup",
    COL_FILTER_CONCATENATED_WORDS_MODIFIED: "Concatenated words<br>(max Modern Greek token >25 chars)",
    COL_DOCS_DROPPED_SINGLE_TEXT_UNIT: "Document dropped (single text unit)",
    COL_CONTENT_FILTER_MODIFIED: "Filter (overall)",
}

# Drop reason columns, labels, and colors
_DROP_COLS = [
    (COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS, "Zero Modern Greek chars", _DROP_COLORS[0]),
    (
        COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO,
        "Low Modern Greek ratio (<30%)",
        _DROP_COLORS[1],
    ),
    (COL_TEXT_UNITS_DROPPED_DUPE, "Exact duplicate", _DROP_COLORS[2]),
    (
        COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS,
        "Concatenated words<br>(max Modern Greek token >25 chars)",
        _DROP_COLORS[3],
    ),
]

# Bin edges for per-document line count distributions
_LINE_BINS: list[tuple[int, int, str]] = [
    (0, 1, "0"),
    (1, 2, "1"),
    (2, 3, "2"),
    (3, 5, "3–4"),
    (5, 10, "5–9"),
    (10, 20, "10–19"),
    (20, 50, "20–49"),
    (50, 100, "50–99"),
    (100, 10_000, "100+"),
]

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

_GRID = dict(showgrid=True, gridcolor="#eee", zeroline=False)
_NO_GRID = dict(showgrid=False, zeroline=False)
_BARGAP = 0.05  # standard histogram gap
_BARGAP_TIER = 0.2  # tier bar charts
_OPACITY = 0.85
_H_SINGLE = 600  # standard single-plot height
_H_DOUBLE = 700  # two-subplot height
_H_TRIPLE = 1100  # three-row subplot height

_Y_DOCUMENTS = "Documents"
_Y_TEXT_UNITS = "Text Units"
_Y_PCT = "% of Documents"

_LAYOUT_BASE = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="Arial", size=13, color="#222"),
    legend=dict(bgcolor="rgba(255,255,255,0.85)", bordercolor="#ccc", borderwidth=1),
    showlegend=False,
)

# Overlay colours: before filtering = existing palette, after filtering = lighter teal
_C_BEFORE = _C_BAR  # dark navy  (index 6)
_C_AFTER = _C_MID  # mid teal   (index 3) — same palette, clearly lighter

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _filter_modern_greek_docs(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Keep only Modern Greek documents, matching the sanitize pipeline filter."""
    return lf.filter(pl.col(COL_DETECTED_LANGUAGE) == "el")


def _filter_modern_greek_with_count(lf: pl.LazyFrame) -> tuple[pl.LazyFrame, int]:
    """
    Filter to Modern Greek documents and return (lf_filtered, row_count).

    The count is obtained via a push-down aggregation — the full frame is never
    collected. The returned LazyFrame re-applies the same filter so downstream
    queries also benefit from predicate push-down.
    """
    lf_filtered = _filter_modern_greek_docs(lf)
    total = lf_filtered.select(pl.len()).collect().item()
    return lf_filtered, total


def _filter_modern_greek_filtered_with_count(
    lf: pl.LazyFrame, col: str
) -> tuple[pl.LazyFrame, int]:
    """
    Filter to Modern Greek docs with non-null values in col; return (lf, row_count).

    The count is obtained via a push-down aggregation — the full frame is never
    collected.
    """
    lf_filtered = _filter_modern_greek_docs(lf).filter(pl.col(col).is_not_null())
    total = lf_filtered.select(pl.len()).collect().item()
    return lf_filtered, total


def _count(lf: pl.LazyFrame) -> int:
    """Return row count of a LazyFrame."""
    return lf.select(pl.len()).collect().item()


def _stat_exprs(col: str) -> list:
    """Return the standard stat expressions for a single column."""
    c = pl.col(col).cast(pl.Float64).fill_nan(None)
    return [
        c.mean().alias("mean"),
        c.median().alias("median"),
        c.quantile(0.90).alias("p90"),
        c.quantile(0.10).alias("p10"),
        c.min().alias("min"),
        c.max().alias("max"),
        c.sum().alias("sum"),
    ]


def _stats(lf: pl.LazyFrame, col: str) -> dict:
    return lf.select(_stat_exprs(col)).collect().row(0, named=True)


def _bin_counts(
    lf: pl.LazyFrame,
    col: str,
    bins: Sequence[tuple[int | float, int | float, str]],
) -> tuple[list[str], list[int], list[float]]:
    bin_exprs = [
        ((pl.col(col) >= lo) & (pl.col(col) < hi)).sum().cast(pl.Int64).alias(label)
        for lo, hi, label in bins
    ]
    total_expr = pl.len().alias("__total__")
    row = lf.select([total_expr] + bin_exprs).collect().row(0, named=True)
    total = row["__total__"]
    labels = [label for _, _, label in bins]
    counts = [int(row[label]) for label in labels]
    pcts = [100 * n / total for n in counts]
    return labels, counts, pcts


def _hist_df(
    lf: pl.LazyFrame,
    col: str,
    bins: Sequence[float] | None = None,
    bin_count: int = 100,
) -> pl.DataFrame:
    """
    Return a (breakpoint, category, count) DataFrame from a lazy histogram.

    Pass explicit `bins` (edge list) to match specific bin edges, or omit to
    let Polars auto-compute `bin_count` uniform bins. Uses Expr.hist() so only
    the aggregated bin counts are collected — the raw column is never materialised.
    """
    hist_expr = pl.col(col).hist(
        bins=bins,
        bin_count=None if bins is not None else bin_count,
        include_breakpoint=True,
        include_category=True,
    )
    return lf.select(hist_expr).collect().unnest(col)


# ---------------------------------------------------------------------------
# Figure / annotation helpers
# ---------------------------------------------------------------------------


def _save(fig: go.Figure, plots_dir: Path, stem: str) -> None:
    fig.write_html(plots_dir / f"{stem}.html")
    fig.write_image(plots_dir / f"{stem}.png", width=1920, height=1080, scale=2)


def _add_mean_median_vlines(
    fig: go.Figure,
    s: dict,
    fmt: str = ",.2f",
    row: int = 1,
    col: int = 1,
    yref: str | None = None,
    xmax: float | None = None,
) -> None:
    """
    Add dashed mean and median vertical lines with inline annotations to a subplot.

    When xmax is set and a value exceeds it, the vline is omitted and the annotation
    is pinned to the right edge with a '>' prefix to indicate the value is out of range.
    """
    if yref is None:
        yref = "y domain" if row == 1 else f"y{row} domain"
    for x, label, xanchor, color in [
        (
            s["mean"],
            f"mean {int(round(s['mean'])):,}" if fmt == ",d" else f"mean {s['mean']:{fmt}}",
            "left",
            _LINE_MEAN,
        ),
        (
            s["median"],
            f"median {int(round(s['median'])):,}" if fmt == ",d" else f"median {s['median']:{fmt}}",
            "right",
            _LINE_MEDIAN,
        ),
    ]:
        clipped = xmax is not None and x > xmax
        ann_x = xmax if clipped else x
        ann_text = f"<b>{label} (off-scale)</b>" if clipped else f"<b>{label}</b>"
        ann_xanchor = "right" if clipped else xanchor
        ann_y = 0.94 if clipped else 1
        if not clipped:
            fig.add_vline(x=x, line_dash="dash", line_color=color, line_width=1.5, row=row, col=col)
        fig.add_annotation(
            x=ann_x,
            y=ann_y,
            yref=yref,
            text=ann_text,
            showarrow=False,
            xanchor=ann_xanchor,
            yanchor="top",
            font=dict(size=11, color=color),
            bgcolor="rgba(255,255,255,0.75)",
            row=row,
            col=col,
        )


def _add_vline_annotated(
    fig: go.Figure, x: float, label: str, color: str, xanchor: str = "left"
) -> None:
    fig.add_vline(x=x, line_dash="dash", line_color=color, line_width=1.5)
    fig.add_annotation(
        x=x,
        y=1,
        yref="paper",
        text=f"<b>{label}</b><br>{x:,.2f}",
        showarrow=False,
        xanchor=xanchor,
        yanchor="top",
        font=dict(size=11, color=color),
        bgcolor="rgba(255,255,255,0.75)",
    )


def _corner_annotation(fig: go.Figure, text: str, font_size: int = 14) -> None:
    fig.add_annotation(
        x=1,
        y=1,
        xref="paper",
        yref="paper",
        text=text,
        showarrow=False,
        xanchor="right",
        yanchor="top",
        font=dict(size=font_size, color="#333"),
        bgcolor="rgba(255,255,255,0.75)",
    )


def _corner_annotation_row(fig: go.Figure, text: str, row: int, font_size: int = 14) -> None:
    """Top-right annotation anchored to a specific subplot row's y-domain."""
    yref = f"y{'' if row == 1 else row} domain"
    fig.add_annotation(
        x=1,
        y=1,
        xref="paper",
        yref=yref,
        text=text,
        showarrow=False,
        xanchor="right",
        yanchor="top",
        font=dict(size=font_size, color="#333"),
        bgcolor="rgba(255,255,255,0.75)",
    )


def _subplot_stat_annotation(fig: go.Figure, idx: int, text: str) -> None:
    xref = f"x{idx + 1} domain" if idx > 0 else "x domain"
    yref = f"y{idx + 1} domain" if idx > 0 else "y domain"
    fig.add_annotation(
        x=1,
        y=1,
        xref=xref,
        yref=yref,
        text=text,
        showarrow=False,
        xanchor="right",
        yanchor="top",
        font=dict(size=10, color="#333"),
        bgcolor="rgba(255,255,255,0.75)",
    )


def _apply_corner_annotations(
    fig: go.Figure,
    text_before: str,
    text_after: str | None,
    has_filtered: bool,
) -> None:
    """Place corner stat labels; row-anchored when before/after subplots are present."""
    if has_filtered:
        _corner_annotation_row(fig, text_before, row=1)
        _corner_annotation_row(fig, text_after, row=2)
    else:
        _corner_annotation(fig, text_before)


# ---------------------------------------------------------------------------
# Reusable chart builders
# ---------------------------------------------------------------------------


def _tier_bar_chart(
    lf: pl.LazyFrame,
    col: str,
    edges: list,
    label_fmt: str,
    hi_cap: float,
    title: str,
    axis_labels: dict,
    color_scale: list,
    stat_text: str,
) -> go.Figure:
    bins = [
        (lo, hi, label_fmt.format(lo=lo, hi=min(hi, hi_cap)))
        for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]
    labels, counts, pcts = _bin_counts(lf, col, bins)
    df_bins = pl.DataFrame(
        {
            "tier": labels,
            "pct": pcts,
            "count": counts,
            "count_label": [f"{n:,}<br>docs" for n in counts],
        }
    )
    fig = px.bar(
        df_bins,
        x="tier",
        y="pct",
        color="tier",
        color_discrete_sequence=color_scale,
        text="count_label",
        title=title,
        labels=axis_labels,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(bargap=_BARGAP_TIER, **_LAYOUT_BASE)
    fig.update_xaxes(**_NO_GRID)
    fig.update_yaxes(**_GRID, range=[0, max(pcts) * 1.15])
    _corner_annotation(fig, stat_text)
    return fig


def _before_after_bar_chart(
    lf_before: pl.LazyFrame,
    col_before: str,
    s_before: dict,
    total_before: int,
    lf_after: pl.LazyFrame,
    col_after: str,
    s_after: dict,
    total_after: int,
    title: str,
    x_title: str,
    y_title: str,
    corner_before: str,
    corner_after: str,
    edges: Sequence[float],
    fmt: str = ",.2f",
    xmax: float | None = None,
) -> go.Figure:
    """Build a 2-row before/after bar chart from hist_df data."""
    hist_before = _hist_df(lf_before, col_before, bins=edges)
    hist_after = _hist_df(lf_after, col_after, bins=edges)

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            f"Before filtering — <b>{total_before:,} docs</b>",
            f"After filtering — <b>{total_after:,} docs</b>",
        ),
        vertical_spacing=0.18,
    )
    fig.add_trace(
        go.Bar(
            x=hist_before["breakpoint"].to_list(),
            y=hist_before["count"].to_list(),
            marker_color=_C_BEFORE,
            name="before filtering",
        ),
        row=1,
        col=1,
    )
    _add_mean_median_vlines(fig, s_before, fmt=fmt, row=1, col=1, xmax=xmax)
    fig.add_trace(
        go.Bar(
            x=hist_after["breakpoint"].to_list(),
            y=hist_after["count"].to_list(),
            marker_color=_C_AFTER,
            name="after filtering",
        ),
        row=2,
        col=1,
    )
    _add_mean_median_vlines(fig, s_after, fmt=fmt, row=2, col=1, xmax=xmax)
    fig.update_layout(title=title, height=_H_TRIPLE, bargap=_BARGAP, **_LAYOUT_BASE)
    fig.update_xaxes(**_GRID, title_text=x_title)
    fig.update_yaxes(**_GRID, title_text=y_title)
    _apply_corner_annotations(fig, corner_before, corner_after, has_filtered=True)
    return fig


def _spacy_histogram(
    lf: pl.LazyFrame,
    col: str,
    title: str,
    x_label: str,
    color: str,
    plots_dir: Path,
    stem: str,
    nbins: int = 60,
    y_label: str = _Y_DOCUMENTS,
    corner_label: str | None = None,
    xbins: dict | None = None,
    clip_p90: bool = False,
    subtitle: str | None = None,
) -> None:
    s = _stats(lf, col)

    p90 = s["p90"]
    parts = []
    if clip_p90:
        parts.append(f"x-axis capped at p90 ({p90:,.1f})")
    if subtitle:
        parts.append(subtitle)
    subtitle_line = f"<br><sup>{' · '.join(parts)}</sup>" if parts else ""

    if xbins is not None:
        hist = _hist_df(
            lf, col, bins=list(range(xbins["start"], int(p90) + xbins["size"], xbins["size"]))
        )
        hist_kwargs: dict = dict(
            x=hist["breakpoint"].to_list(),
            y=hist["count"].to_list(),
            marker_color=color,
            opacity=_OPACITY,
        )
        trace = go.Bar(**hist_kwargs)
    else:
        hist = _hist_df(lf, col, bin_count=nbins)
        trace = go.Bar(
            x=hist["breakpoint"].to_list(),
            y=hist["count"].to_list(),
            marker_color=color,
            opacity=_OPACITY,
        )

    fig = go.Figure()
    fig.add_trace(trace)
    fig.update_layout(
        title=f"<b>{title}</b>{subtitle_line}",
        xaxis_title=x_label,
        yaxis_title=y_label,
        bargap=_BARGAP,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_GRID, **({"range": [0, p90]} if clip_p90 else {}))
    fig.update_yaxes(**_GRID)
    _add_vline_annotated(fig, s["mean"], "mean", _LINE_MEAN)
    _add_vline_annotated(fig, s["median"], "median", _LINE_MEDIAN, xanchor="right")
    if corner_label is not None:
        _corner_annotation(fig, corner_label)
    _save(fig, plots_dir, stem)


# ---------------------------------------------------------------------------
# 11a — Dataset-level plots
# ---------------------------------------------------------------------------


def _plot_flags(
    lf: pl.LazyFrame,
    labels: dict,
    title: str,
    stem: str,
    plots_dir: Path,
) -> None:
    """Collect only the flag columns needed, then build the grouped bar chart."""
    total, df = pl.collect_all(
        [
            lf.select(pl.len()),
            lf.select(list(labels.keys())),
        ]
    )
    total = total.item()
    df = df
    rows = []
    for col, label in labels.items():
        true_n = int(df[col].sum())
        false_n = total - true_n
        rows.append({"flag": label, "value": "true", "pct": 100 * true_n / total, "count": true_n})
        rows.append(
            {"flag": label, "value": "false", "pct": 100 * false_n / total, "count": false_n}
        )
    fig = px.bar(
        pl.DataFrame(rows),
        x="flag",
        y="pct",
        color="value",
        color_discrete_map={"true": _TRUE_COLOR, "false": _FALSE_COLOR},
        text="count",
        title=title,
        labels={"flag": "Pipeline Stage", "pct": _Y_PCT, "value": "Modified"},
        category_orders={"value": ["true", "false"]},
    )
    fig.update_traces(
        texttemplate="%{text:,}<br>docs", textposition="outside", textfont=dict(size=11)
    )
    fig.update_layout(barmode="group", bargap=0.4, **_LAYOUT_BASE)
    fig.update_layout(showlegend=True)
    fig.update_xaxes(**_NO_GRID)
    fig.update_yaxes(**_GRID, range=[0, 110])
    _save(fig, plots_dir, stem)


def plot_sanitize_flags(lf_docs: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total = _filter_modern_greek_with_count(lf_docs)
    _plot_flags(
        lf,
        _SANITIZE_FLAG_LABELS,
        f"<b>[source: {spider}] Sanitize Step Flags</b><br><sup>% of documents modified vs. unchanged per sanitize step — <b>{total:,} Modern Greek documents</b></sup>",
        "dataset_sanitize_flags",
        plots_dir,
    )


def plot_filter_flags(lf_docs: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total = _filter_modern_greek_with_count(lf_docs)
    _plot_flags(
        lf,
        _FILTER_FLAG_LABELS,
        f"<b>[source: {spider}] Filter Step Flags</b><br><sup>% of documents with text units dropped vs. unaffected per filter step — <b>{total:,} Modern Greek documents</b></sup>",
        "dataset_filter_flags",
        plots_dir,
    )


def plot_filter_text_unit_totals(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf = lf.filter(pl.col(COL_TEXT_UNITS_TOTAL).is_not_null())
    total_docs = _count(lf)

    agg_exprs = [
        pl.col(COL_TEXT_UNITS_TOTAL).cast(pl.Int64).sum().alias(COL_TEXT_UNITS_TOTAL),
        pl.col(COL_TEXT_UNITS_KEPT).cast(pl.Int64).sum().alias(COL_TEXT_UNITS_KEPT),
    ] + [pl.col(col).cast(pl.Int64).sum().alias(col) for col, _, _ in _DROP_COLS]

    totals = lf.select(agg_exprs).collect().row(0, named=True)
    total_text_units = totals[COL_TEXT_UNITS_TOTAL]
    kept = totals[COL_TEXT_UNITS_KEPT]
    dropped = total_text_units - kept
    kept_pct = 100 * kept / total_text_units if total_text_units else 0
    dropped_pct = 100 * dropped / total_text_units if total_text_units else 0

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Text Units Kept vs Dropped (corpus totals)", "Drop Reason Breakdown"),
        column_widths=[0.4, 0.6],
    )
    fig.add_trace(
        go.Bar(
            x=["Kept", "Dropped"],
            y=[kept, dropped],
            marker_color=[_LINE_MEDIAN, _LINE_MEAN],
            text=[f"{kept:,}", f"{dropped:,}"],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[label for _, label, _ in _DROP_COLS],
            y=[totals[col] for col, _, _ in _DROP_COLS],
            marker_color=[color for _, _, color in _DROP_COLS],
            text=[f"{totals[col]:,}" for col, _, _ in _DROP_COLS],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title_text=(
            f"<b>[source: {spider}] Filter Step — Text Unit Totals</b><br>"
            f"<sup>total text units: {total_text_units:,} · kept: {kept:,} ({kept_pct:.1f}%) · "
            f"dropped: {dropped:,} ({dropped_pct:.1f}%) — <b>{total_docs:,} Modern Greek documents</b></sup>"
        ),
        height=_H_SINGLE,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_NO_GRID)
    fig.update_xaxes(title_text="Outcome", row=1, col=1)
    fig.update_xaxes(title_text="Drop reason", row=1, col=2)
    fig.update_yaxes(**_GRID, title_text=_Y_TEXT_UNITS, row=1, col=1)
    fig.update_yaxes(**_GRID, title_text=f"{_Y_TEXT_UNITS} dropped", row=1, col=2)
    _save(fig, plots_dir, "dataset_filter_text_unit_totals")


def plot_language_donut(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    raw = lf.group_by(COL_DETECTED_LANGUAGE).agg(pl.len().alias("count")).collect()
    count_map: dict[str, int] = dict(
        zip(raw[COL_DETECTED_LANGUAGE].to_list(), raw["count"].to_list(), strict=True)
    )
    n_el = count_map.get("el", 0)
    n_en = count_map.get("en", 0)
    n_other = sum(v for k, v in count_map.items() if k not in ("el", "en"))
    total = n_el + n_en + n_other

    labels = ["el", "en", "other"]
    values = [n_el, n_en, n_other]
    text_labels = [
        f"<b>{lang}</b><br>{count:,} ({100 * count / total:.1f}%)"
        for lang, count in zip(labels, values, strict=True)
    ]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.45,
            pull=[0.0, 0.12, 0.12],
            marker=dict(
                colors=[_MODERN_GREEK_BLUE, _ENGLISH_AMBER, "#AAB7B8"],
                line=dict(color="white", width=2),
            ),
            text=text_labels,
            textinfo="text",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>%{value:,} documents<br>%{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"<b>[source: {spider}] Detected Language Distribution</b><br><sup>Modern Greek (el) · English (en) · Other</sup>",
        **_LAYOUT_BASE,
        annotations=[
            dict(text=f"<b>{total:,}</b><br>docs", x=0.5, y=0.5, font_size=15, showarrow=False)
        ],
    )
    _save(fig, plots_dir, "doc_language_distribution")


def plot_all_dataset(lf_docs: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    section_dir = plots_dir / "section_a"
    ensure_dirs(section_dir)
    plot_sanitize_flags(lf_docs, section_dir, spider)
    plot_filter_flags(lf_docs, section_dir, spider)
    plot_filter_text_unit_totals(lf_docs, section_dir, spider)
    plot_language_donut(lf_docs, section_dir, spider)
    plot_domain_treemap(lf_docs, section_dir, spider)


# ---------------------------------------------------------------------------
# 11b — Document-level plots
# ---------------------------------------------------------------------------


def plot_char_counts(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total_greek = _filter_modern_greek_with_count(lf)
    s_char_df, s_non_ws_df, s_special_df = pl.collect_all(
        [
            lf.select(_stat_exprs(COL_CHAR_COUNT)),
            lf.select(_stat_exprs(COL_NON_WS_CHAR_COUNT)),
            lf.select(_stat_exprs(COL_SPECIAL_CHAR_COUNT)),
        ]
    )
    s = {
        "char": s_char_df.row(0, named=True),
        "non_ws": s_non_ws_df.row(0, named=True),
        "special": s_special_df.row(0, named=True),
    }

    hist_char, hist_non_ws, hist_special = pl.collect_all(
        [
            lf.select(
                pl.col(COL_CHAR_COUNT).hist(
                    bins=list(
                        range(
                            0,
                            int(s["char"]["p90"]) + max(1, int(s["char"]["p90"] / 100)),
                            max(1, int(s["char"]["p90"] / 100)),
                        )
                    ),
                    include_breakpoint=True,
                    include_category=True,
                )
            ),
            lf.select(
                pl.col(COL_NON_WS_CHAR_COUNT).hist(
                    bins=list(
                        range(
                            0,
                            int(s["non_ws"]["p90"]) + max(1, int(s["non_ws"]["p90"] / 100)),
                            max(1, int(s["non_ws"]["p90"] / 100)),
                        )
                    ),
                    include_breakpoint=True,
                    include_category=True,
                )
            ),
            lf.select(
                pl.col(COL_SPECIAL_CHAR_COUNT).hist(
                    bins=list(
                        range(
                            0,
                            int(s["special"]["p90"]) + max(1, int(s["special"]["p90"] / 100)),
                            max(1, int(s["special"]["p90"] / 100)),
                        )
                    ),
                    include_breakpoint=True,
                    include_category=True,
                )
            ),
        ]
    )
    hist_char = hist_char.unnest(COL_CHAR_COUNT)
    hist_non_ws = hist_non_ws.unnest(COL_NON_WS_CHAR_COUNT)
    hist_special = hist_special.unnest(COL_SPECIAL_CHAR_COUNT)

    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=(
            "Character Count per Document",
            "Non-Whitespace Character Count per Document",
            "Special Character Count per Document",
        ),
        vertical_spacing=0.14,
    )
    for row, key, hist, color in [
        (1, "char", hist_char, _C_BAR),
        (2, "non_ws", hist_non_ws, _DARKMINT[4]),
        (3, "special", hist_special, _C_MID),
    ]:
        fig.add_trace(
            go.Bar(
                x=hist["breakpoint"].to_list(),
                y=hist["count"].to_list(),
                marker_color=color,
                opacity=_OPACITY,
            ),
            row=row,
            col=1,
        )
        fig.update_xaxes(**_GRID, title_text="Count", range=[0, s[key]["p90"]], row=row, col=1)
        fig.update_yaxes(**_GRID, title_text=_Y_DOCUMENTS, row=row, col=1)
        _add_mean_median_vlines(fig, s[key], fmt=",.2f", row=row, col=1, xmax=s[key]["p90"])

    for row, key, yref, xref in [
        (1, "char", "y domain", "x domain"),
        (2, "non_ws", "y2 domain", "x2 domain"),
        (3, "special", "y3 domain", "x3 domain"),
    ]:
        fig.add_annotation(
            x=1,
            y=1,
            xref=xref,
            yref=yref,
            text=f"<b>min: {int(s[key]['min']):,}  max: {int(s[key]['max']):,}  total: {int(s[key]['sum']):,}</b>",
            showarrow=False,
            xanchor="right",
            yanchor="top",
            font=dict(size=11, color="#333"),
            bgcolor="rgba(255,255,255,0.75)",
            row=row,
            col=1,
        )

    fig.update_layout(
        title_text=(
            f"<b>[source: {spider}] Character Counts per Document</b><br>"
            f"<sup>x-axis capped at p90 — <b>{total_greek:,} Modern Greek documents</b></sup>"
        ),
        bargap=_BARGAP,
        height=_H_TRIPLE,
        **_LAYOUT_BASE,
    )
    _save(fig, plots_dir, "doc_char_counts")


def plot_special_char_pct(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total_greek = _filter_modern_greek_with_count(lf)
    s = _stats(lf, COL_SPECIAL_CHAR_PCT)
    fig = _tier_bar_chart(
        lf,
        col=COL_SPECIAL_CHAR_PCT,
        edges=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 101],
        label_fmt="{lo}–{hi}%",
        hi_cap=100,
        title=f"<b>[source: {spider}] Special Character % per Document</b><br><sup>% of documents per special-char band (special chars / non-whitespace chars) — <b>{total_greek:,} Modern Greek documents</b></sup>",
        axis_labels={"tier": "Special Char % Tier (of non-whitespace chars)", "pct": _Y_PCT},
        color_scale=_DARKMINT,
        stat_text=f"<b>min: {s['min']:.2f}%  max: {s['max']:.2f}%  mean: {s['mean']:.2f}%  median: {s['median']:.2f}%</b>",
    )
    _save(fig, plots_dir, "doc_special_char_pct")


def plot_modern_greek_confidence(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total_greek = _filter_modern_greek_with_count(lf)
    s = _stats(lf, COL_LANGUAGE_PROB_EL)
    fig = _tier_bar_chart(
        lf,
        col=COL_LANGUAGE_PROB_EL,
        edges=[0.00, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.01],
        label_fmt="{lo:.2f} – {hi:.2f}",
        hi_cap=1.00,
        title=f"<b>[source: {spider}] Modern Greek Language Confidence Tier Distribution</b><br><sup>% of documents per confidence band — <b>{total_greek:,} Modern Greek documents</b></sup>",
        axis_labels={"tier": "Confidence Tier", "pct": _Y_PCT},
        color_scale=_DARKMINT,
        stat_text=f"<b>min: {s['min']:.3f}  max: {s['max']:.3f}  mean: {s['mean']:.3f}  median: {s['median']:.3f}</b>",
    )
    _save(fig, plots_dir, "doc_modern_greek_confidence")


def plot_domain_treemap(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf, total_greek = _filter_modern_greek_with_count(lf)
    df = (
        lf.group_by(COL_DOMAIN)
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
        .collect()
    )
    df.write_csv(plots_dir / "doc_domain_counts.csv")
    total = df["count"].sum()
    df = df.with_columns((pl.col("count") * 100 / total).round(2).alias("pct"))
    fig = px.treemap(
        df,
        path=[COL_DOMAIN],
        values="count",
        color="count",
        color_continuous_scale="Darkmint",
        custom_data=["pct"],
        title=f"<b>[source: {spider}] Documents per Domain</b><br><sup>area ∝ document count — <b>{total_greek:,} Modern Greek documents</b></sup>",
    )
    fig.update_traces(
        texttemplate="<b>%{label}</b><br>%{value:,}<br>%{customdata[0]:.1f}%",
        hovertemplate="<b>%{label}</b><br>%{value:,} documents<br>%{customdata[0]:.2f}%<extra></extra>",
    )
    fig.update_layout(margin=dict(t=60, l=10, r=10, b=10), **_LAYOUT_BASE)
    _save(fig, plots_dir, "doc_domain_treemap")


def plot_filter_text_unit_distributions(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    _filter_cols = [
        COL_TEXT_UNITS_TOTAL,
        COL_TEXT_UNITS_KEPT,
        COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS,
        COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO,
        COL_TEXT_UNITS_DROPPED_DUPE,
        COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS,
    ]
    lf_filtered = lf.filter(pl.col(COL_TEXT_UNITS_TOTAL).is_not_null()).select(_filter_cols)
    total = _count(lf_filtered)
    _BIN_COLORS = (_DARKMINT * 2)[: len(_LINE_BINS)]
    stat_cols = [
        (COL_TEXT_UNITS_TOTAL, "Total Text Units per Document", _BIN_COLORS),
        (COL_TEXT_UNITS_KEPT, "Text Units Kept per Document", _BIN_COLORS),
        (
            COL_TEXT_UNITS_DROPPED_ZERO_MODERN_GREEK_CHARS,
            "Text Units Dropped: Zero Modern Greek chars",
            _BIN_COLORS,
        ),
        (
            COL_TEXT_UNITS_DROPPED_LOW_MODERN_GREEK_RATIO,
            "Text Units Dropped: Low Modern Greek ratio (<30%)",
            _BIN_COLORS,
        ),
        (
            COL_TEXT_UNITS_DROPPED_DUPE,
            "Text Units Dropped: Exact duplicate (lowercased)",
            _BIN_COLORS,
        ),
        (
            COL_TEXT_UNITS_DROPPED_CONCATENATED_WORDS,
            "Text Units Dropped: Concatenated words (max Modern Greek token >25 chars)",
            _BIN_COLORS,
        ),
    ]
    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[label for _, label, _ in stat_cols],
        vertical_spacing=0.14,
        horizontal_spacing=0.1,
    )
    stats_results = pl.collect_all(
        [lf_filtered.select(_stat_exprs(col)) for col, _, _ in stat_cols]
    )
    all_stats = {
        col: stats_results[i].row(0, named=True) for i, (col, _, _) in enumerate(stat_cols)
    }

    for idx, (col, label, colors) in enumerate(stat_cols):
        row, c = divmod(idx, 2)
        row, c = row + 1, c + 1
        bin_labels, counts, pcts = _bin_counts(lf_filtered, col, _LINE_BINS)
        s = all_stats[col]
        fig.add_trace(
            go.Bar(
                x=bin_labels,
                y=pcts,
                marker_color=colors[: len(bin_labels)],
                text=[f"{n:,}<br>docs" for n in counts],
                textposition="outside",
                name=label,
                showlegend=False,
                hovertemplate="%{x} text units: %{y:.1f}% of documents<extra></extra>",
            ),
            row=row,
            col=c,
        )
        _subplot_stat_annotation(
            fig,
            idx,
            f"<b>mean: {s['mean']:.1f}  median: {s['median']:.0f}  max: {int(s['max']):,}</b>",
        )
        fig.update_xaxes(**_NO_GRID, title_text="Text units per document", row=row, col=c)
        fig.update_yaxes(**_GRID, title_text=_Y_PCT, row=row, col=c)

    fig.update_layout(
        title_text=f"<b>[source: {spider}] Filter Step — Per-Document Text Unit Count Distributions</b><br><sup>% of documents per bin — <b>{total:,} Modern Greek documents</b></sup>",
        height=_H_TRIPLE,
        bargap=0.15,
        **_LAYOUT_BASE,
    )
    _save(fig, plots_dir, "doc_filter_text_unit_distributions")


def plot_modern_greek_char_ratio(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    lf_modern_greek, total = _filter_modern_greek_with_count(lf)
    s = _stats(lf_modern_greek, COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO)
    fig = _tier_bar_chart(
        lf_modern_greek,
        col=COL_DOCUMENT_MODERN_GREEK_CHAR_RATIO,
        edges=[0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01],
        label_fmt="{lo:.1f}–{hi:.1f}",
        hi_cap=1.00,
        title=f"<b>[source: {spider}] Modern Greek Character Ratio per Document</b><br><sup>% of documents per Modern Greek alpha char ratio band — <b>{total:,} Modern Greek documents</b></sup>",
        axis_labels={"tier": "Modern Greek Char Ratio Tier", "pct": _Y_PCT},
        color_scale=_DARKMINT,
        stat_text=f"<b>min: {s['min']:.3f}  max: {s['max']:.3f}  mean: {s['mean']:.3f}  median: {s['median']:.3f}</b>",
    )
    _save(fig, plots_dir, "doc_modern_greek_char_ratio")


def plot_all_doc(lf: pl.LazyFrame, plots_dir: Path, spider: str) -> None:
    section_dir = plots_dir / "section_b"
    ensure_dirs(section_dir)
    plot_char_counts(lf, section_dir, spider)
    plot_special_char_pct(lf, section_dir, spider)
    plot_modern_greek_confidence(lf, section_dir, spider)
    plot_filter_text_unit_distributions(lf, section_dir, spider)
    plot_modern_greek_char_ratio(lf, section_dir, spider)


# ---------------------------------------------------------------------------
# 11c — Text unit plots
# ---------------------------------------------------------------------------


def _vc_stats_and_counts(lf: pl.LazyFrame, col: str) -> tuple[dict, pl.DataFrame]:
    """Stats + value_counts for a scalar integer column — no full frame collected."""
    s_df, vc_df = pl.collect_all(
        [
            lf.select(_stat_exprs(col)),
            lf.group_by(col).agg(pl.len().alias("count")).sort(col),
        ]
    )
    return s_df.row(0, named=True), vc_df


def plot_text_unit_count(
    lf_docs: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
) -> None:
    lf_docs, total = _filter_modern_greek_with_count(lf_docs)
    s, vc_df = _vc_stats_and_counts(lf_docs, COL_TEXT_UNIT_COUNT)
    p90 = s["p90"]

    col_f = COL_TEXT_UNIT_COUNT + "_filtered"
    lf_f, total_f = _filter_modern_greek_filtered_with_count(lf_docs, col_f)
    s_f, vc_df_f = _vc_stats_and_counts(lf_f, col_f)
    p90 = max(p90, s_f["p90"])

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            f"Before filtering — <b>{total:,} docs</b>",
            f"After filtering — <b>{total_f:,} docs</b>",
        ),
        vertical_spacing=0.18,
    )
    fig.add_trace(
        go.Bar(
            x=vc_df[COL_TEXT_UNIT_COUNT].to_list(),
            y=vc_df["count"].to_list(),
            marker_color=_C_BEFORE,
            name="before filtering",
        ),
        row=1,
        col=1,
    )
    _add_mean_median_vlines(fig, s, fmt=",d", row=1, col=1, xmax=p90)
    fig.add_trace(
        go.Bar(
            x=vc_df_f[col_f].to_list(),
            y=vc_df_f["count"].to_list(),
            marker_color=_C_AFTER,
            name="after filtering",
        ),
        row=2,
        col=1,
    )
    _add_mean_median_vlines(fig, s_f, fmt=",d", row=2, col=1, xmax=p90)
    fig.update_layout(
        title=f"<b>[source: {spider}] Text Units per Document</b><br><sup>x-axis capped at p90</sup>",
        height=_H_TRIPLE,
        bargap=_BARGAP,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_GRID, title_text="Text Unit Count", range=[0, p90])
    fig.update_yaxes(**_GRID, title_text=_Y_DOCUMENTS)
    _apply_corner_annotations(
        fig,
        f"<b>min: {int(s['min']):,}  max: {int(s['max']):,}</b>",
        f"<b>min: {int(s_f['min']):,}  max: {int(s_f['max']):,}</b>",
        has_filtered=True,
    )
    _save(fig, plots_dir, "text_unit_count")


def plot_tokens_with_without_stopwords(
    lf_docs: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
) -> None:
    lf_docs, total = _filter_modern_greek_with_count(lf_docs)

    col_total_f = COL_TEXT_UNIT_TOTAL_TOKENS + "_filtered"
    col_nosw_f = COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS + "_filtered"
    lf_f, total_f = _filter_modern_greek_filtered_with_count(lf_docs, col_total_f)

    s_total, s_nosw, s_total_f, s_nosw_f = [
        r.row(0, named=True)
        for r in pl.collect_all(
            [
                lf_docs.select(_stat_exprs(COL_TEXT_UNIT_TOTAL_TOKENS)),
                lf_docs.select(_stat_exprs(COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS)),
                lf_f.select(_stat_exprs(col_total_f)),
                lf_f.select(_stat_exprs(col_nosw_f)),
            ]
        )
    ]
    p90_total = max(s_total["p90"], s_total_f["p90"])
    p90_nosw = max(s_nosw["p90"], s_nosw_f["p90"])
    bin_total = max(1, int(p90_total / 100))
    bin_nosw = max(1, int(p90_nosw / 100))
    edges_total = list(range(0, int(p90_total) + bin_total, bin_total))
    edges_nosw = list(range(0, int(p90_nosw) + bin_nosw, bin_nosw))

    hist_total, hist_nosw, hist_total_f, hist_nosw_f = pl.collect_all(
        [
            lf_docs.select(
                pl.col(COL_TEXT_UNIT_TOTAL_TOKENS).hist(
                    bins=edges_total, include_breakpoint=True, include_category=True
                )
            ),
            lf_docs.select(
                pl.col(COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS).hist(
                    bins=edges_nosw, include_breakpoint=True, include_category=True
                )
            ),
            lf_f.select(
                pl.col(col_total_f).hist(
                    bins=edges_total, include_breakpoint=True, include_category=True
                )
            ),
            lf_f.select(
                pl.col(col_nosw_f).hist(
                    bins=edges_nosw, include_breakpoint=True, include_category=True
                )
            ),
        ]
    )
    hist_total = hist_total.unnest(COL_TEXT_UNIT_TOTAL_TOKENS)
    hist_nosw = hist_nosw.unnest(COL_TEXT_UNIT_TOTAL_TOKENS_NO_STOPWORDS)
    hist_total_f = hist_total_f.unnest(col_total_f)
    hist_nosw_f = hist_nosw_f.unnest(col_nosw_f)

    col_titles = [
        f"Total tokens — before — <b>{total:,} docs</b>",
        f"Total tokens — after — <b>{total_f:,} docs</b>",
        f"Excl. stopwords — before — <b>{total:,} docs</b>",
        f"Excl. stopwords — after — <b>{total_f:,} docs</b>",
    ]
    fig = make_subplots(
        rows=2, cols=2, subplot_titles=col_titles, vertical_spacing=0.18, horizontal_spacing=0.08
    )

    for row, hist, s, xmax in [
        (1, hist_total, s_total, p90_total),
        (2, hist_nosw, s_nosw, p90_nosw),
    ]:
        fig.add_trace(
            go.Bar(
                x=hist["breakpoint"].to_list(),
                y=hist["count"].to_list(),
                marker_color=_C_BEFORE,
                name="before filtering",
            ),
            row=row,
            col=1,
        )
        _add_mean_median_vlines(fig, s, fmt=",.1f", row=row, col=1, xmax=xmax)

    for row, hist_f, s_f, xmax in [
        (1, hist_total_f, s_total_f, p90_total),
        (2, hist_nosw_f, s_nosw_f, p90_nosw),
    ]:
        col_idx = 2 + (row - 1) * 2
        fig.add_trace(
            go.Bar(
                x=hist_f["breakpoint"].to_list(),
                y=hist_f["count"].to_list(),
                marker_color=_C_AFTER,
                name="after filtering",
            ),
            row=row,
            col=2,
        )
        _add_mean_median_vlines(
            fig, s_f, fmt=",.1f", row=row, col=2, yref=f"y{col_idx} domain", xmax=xmax
        )

    fig.update_layout(
        title_text=f"<b>[source: {spider}] Tokens per Document — with vs. without Stopwords</b><br><sup>x-axis capped at p90</sup>",
        height=_H_DOUBLE,
        bargap=_BARGAP,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_GRID, title_text="Token Count", range=[0, p90_total], row=1, col=1)
    fig.update_xaxes(**_GRID, title_text="Token Count", range=[0, p90_nosw], row=2, col=1)
    fig.update_yaxes(**_GRID, title_text=_Y_DOCUMENTS, row=1, col=1)
    fig.update_yaxes(**_GRID, title_text=_Y_DOCUMENTS, row=2, col=1)
    fig.update_xaxes(**_GRID, title_text="Token Count", range=[0, p90_total], row=1, col=2)
    fig.update_xaxes(**_GRID, title_text="Token Count", range=[0, p90_nosw], row=2, col=2)
    fig.update_yaxes(**_GRID, row=1, col=2)
    fig.update_yaxes(**_GRID, row=2, col=2)
    _save(fig, plots_dir, "tokens_with_without_stopwords")


def plot_stop_word_ratio(
    lf_docs: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
) -> None:
    lf_docs, total = _filter_modern_greek_with_count(lf_docs)
    s = _stats(lf_docs, COL_TEXT_UNIT_STOP_WORD_RATIO)
    edges = [
        0.00,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        1.01,
    ]
    bins = [
        (lo, hi, f"{lo:.2f} – {min(hi, 1.00):.2f}")
        for lo, hi in zip(edges[:-1], edges[1:], strict=False)
    ]
    labels, counts, pcts = _bin_counts(lf_docs, COL_TEXT_UNIT_STOP_WORD_RATIO, bins)
    stat_before = f"<b>mean: {s['mean']:.3f}  median: {s['median']:.3f}</b>"

    col_f = COL_TEXT_UNIT_STOP_WORD_RATIO + "_filtered"
    lf_f, total_f = _filter_modern_greek_filtered_with_count(lf_docs, col_f)
    s_f = _stats(lf_f, col_f)
    _, counts_f, pcts_f = _bin_counts(lf_f, col_f, bins)

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            f"Before filtering — <b>{total:,} docs</b>",
            f"After filtering — <b>{total_f:,} docs</b>",
        ),
        vertical_spacing=0.18,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=pcts,
            marker_color=_C_BEFORE,
            name="before filtering",
            text=[f"{n:,}<br>docs" for n in counts],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=pcts_f,
            marker_color=_C_AFTER,
            name="after filtering",
            text=[f"{n:,}<br>docs" for n in counts_f],
            textposition="outside",
        ),
        row=2,
        col=1,
    )

    y_max = max(max(pcts), max(pcts_f))
    fig.update_layout(
        height=_H_TRIPLE,
        title=f"<b>[source: {spider}] Stop Word Ratio per Document</b><br><sup>% of documents per ratio band</sup>",
        bargap=_BARGAP_TIER,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_NO_GRID, title_text="Stop Word Ratio Tier")
    fig.update_yaxes(**_GRID, title_text=_Y_PCT, range=[0, y_max * 1.15])
    _apply_corner_annotations(
        fig,
        stat_before,
        f"<b>mean: {s_f['mean']:.3f}  median: {s_f['median']:.3f}</b>",
        has_filtered=True,
    )
    _save(fig, plots_dir, "stop_word_ratio")


def plot_avg_tokens_per_text_unit(
    lf_docs: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
) -> None:
    lf_docs, total = _filter_modern_greek_with_count(lf_docs)
    col_f = COL_TEXT_UNIT_AVG_TOKENS + "_filtered"
    lf_f, total_f = _filter_modern_greek_filtered_with_count(lf_docs, col_f)

    s, s_f = [
        r.row(0, named=True)
        for r in pl.collect_all(
            [
                lf_docs.select(_stat_exprs(COL_TEXT_UNIT_AVG_TOKENS)),
                lf_f.select(_stat_exprs(col_f)),
            ]
        )
    ]
    p90 = max(s["p90"], s_f["p90"])
    edges = list(range(0, int(p90) + 2))

    fig = _before_after_bar_chart(
        lf_before=lf_docs,
        col_before=COL_TEXT_UNIT_AVG_TOKENS,
        s_before=s,
        total_before=total,
        lf_after=lf_f,
        col_after=col_f,
        s_after=s_f,
        total_after=total_f,
        title=f"<b>[source: {spider}] Avg Tokens per Text Unit (document-level)</b><br><sup>x-axis capped at p90</sup>",
        x_title="Avg Tokens / Text Unit",
        y_title=_Y_DOCUMENTS,
        corner_before=f"<b>min: {s['min']:,.2f}  max: {s['max']:,.2f}</b>",
        corner_after=f"<b>min: {s_f['min']:,.2f}  max: {s_f['max']:,.2f}</b>",
        edges=edges,
        xmax=p90,
    )
    fig.update_xaxes(range=[0, p90])
    _save(fig, plots_dir, "avg_tokens_per_text_unit")


def _list_col_stats_and_vc(lf: pl.LazyFrame, col: str) -> tuple[dict, pl.DataFrame]:
    """
    Compute corpus-wide stats and value_counts for a List[Int32] column.

    A single scan explodes the column in the lazy plan, then collect_all runs
    both the aggregation and the value_counts group_by in one pass. The result
    is two tiny DataFrames — the full flat series is never materialised.
    """
    lf_flat = lf.select(col).explode(col).drop_nulls()
    s_df, vc_df = pl.collect_all(
        [
            lf_flat.select(_stat_exprs(col)),
            lf_flat.group_by(col).agg(pl.len().alias("count")).sort(col),
        ]
    )
    return s_df.row(0, named=True), vc_df


def plot_token_count_per_text_unit(
    lf_text_units: pl.LazyFrame,
    lf_docs: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
    lf_text_units_filtered: pl.LazyFrame | None = None,
) -> None:
    total_docs = _count(_filter_modern_greek_docs(lf_docs))
    s, vc_df = _list_col_stats_and_vc(lf_text_units, COL_TEXT_UNIT_TOKEN_COUNT)
    total_units = int(vc_df["count"].sum())
    p90 = s["p90"]

    s_f = total_units_f = total_docs_f = None
    vc_df_f: pl.DataFrame | None = None
    if lf_text_units_filtered is not None:
        s_f, vc_df_f = _list_col_stats_and_vc(lf_text_units_filtered, COL_TEXT_UNIT_TOKEN_COUNT)
        assert vc_df_f is not None
        total_docs_f = (
            lf_text_units_filtered.select(pl.col(COL_DOCUMENT_HASH).n_unique()).collect().item()
        )
        total_units_f = int(vc_df_f["count"].sum())
        p90 = max(p90, s_f["p90"])

    has_filtered = s_f is not None
    rows = 2 if has_filtered else 1
    titles = (
        (
            f"Before filtering — <b>{total_units:,} text units, {total_docs:,} docs</b>",
            f"After filtering — <b>{total_units_f:,} text units, {total_docs_f:,} docs</b>",
        )
        if has_filtered
        else ("",)
    )
    fig = make_subplots(rows=rows, cols=1, subplot_titles=titles, vertical_spacing=0.18)

    fig.add_trace(
        go.Bar(
            x=vc_df[COL_TEXT_UNIT_TOKEN_COUNT].to_list(),
            y=vc_df["count"].to_list(),
            marker_color=_C_BEFORE,
            name="before filtering",
        ),
        row=1,
        col=1,
    )
    _add_mean_median_vlines(fig, s, fmt=",.1f", row=1, col=1, xmax=p90)

    if has_filtered:
        fig.add_trace(
            go.Bar(
                x=vc_df_f[COL_TEXT_UNIT_TOKEN_COUNT].to_list(),
                y=vc_df_f["count"].to_list(),
                marker_color=_C_AFTER,
                name="after filtering",
            ),
            row=2,
            col=1,
        )
        _add_mean_median_vlines(fig, s_f, fmt=",.1f", row=2, col=1, xmax=p90)

    fig.update_layout(
        height=_H_TRIPLE if has_filtered else _H_SINGLE,
        title=f"<b>[source: {spider}] Token Count per Text Unit (corpus-wide)</b><br><sup>x-axis capped at p90</sup>",
        bargap=_BARGAP,
        **_LAYOUT_BASE,
    )
    fig.update_xaxes(**_GRID, title_text="Token Count", range=[0, p90])
    fig.update_yaxes(**_GRID, title_text="Text Units")
    _apply_corner_annotations(
        fig,
        f"<b>min: {int(s['min']):,}  max: {int(s['max']):,}</b>",
        f"<b>min: {int(s_f['min']):,}  max: {int(s_f['max']):,}</b>" if s_f else None,
        has_filtered,
    )
    _save(fig, plots_dir, "token_count_per_text_unit")


def plot_all_text_units(
    lf_docs: pl.LazyFrame,
    lf_text_units: pl.LazyFrame,
    lf_text_units_filtered: pl.LazyFrame,
    plots_dir: Path,
    spider: str,
) -> None:
    """
    Section 11c — text unit level plots.

    lf_docs should have the _filtered-suffixed aggregation columns joined in
    from the post-filter text unit pipeline run (section 8). Before/after
    filtering panels are added automatically when those columns are present.
    """
    section_dir = plots_dir / "section_c"
    ensure_dirs(section_dir)
    plot_text_unit_count(lf_docs, section_dir, spider)
    plot_tokens_with_without_stopwords(lf_docs, section_dir, spider)
    plot_stop_word_ratio(lf_docs, section_dir, spider)
    plot_avg_tokens_per_text_unit(lf_docs, section_dir, spider)
    plot_token_count_per_text_unit(
        lf_text_units, lf_docs, section_dir, spider, lf_text_units_filtered
    )


# ---------------------------------------------------------------------------
# Corpus-wide plots (combined across all materialized sources)
# ---------------------------------------------------------------------------


def plot_corpus_domain_treemap(lf: pl.LazyFrame, plots_dir: Path) -> None:
    """
    Single-level treemap of domain counts aggregated across every materialized
    source. ``lf`` must already be grouped by ``domain`` (one row per domain,
    summed across sources) with a ``pct`` column, to give an overall picture
    of domain sizes across the entire corpus.
    """
    df = lf.collect()
    total = df["count"].sum()
    fig = px.treemap(
        df,
        path=[COL_DOMAIN],
        values="count",
        color="count",
        color_continuous_scale="Darkmint",
        custom_data=["pct"],
        title=f"<b>[entire corpus] Documents per Domain</b><br><sup>area ∝ document count — <b>{total:,} Modern Greek documents</b></sup>",
    )
    fig.update_traces(
        texttemplate="<b>%{label}</b><br>%{value:,}<br>%{customdata[0]:.1f}%",
        hovertemplate="<b>%{label}</b><br>%{value:,} documents<br>%{customdata[0]:.2f}%<extra></extra>",
    )
    fig.update_layout(margin=dict(t=60, l=10, r=10, b=10), **_LAYOUT_BASE)
    _save(fig, plots_dir, "corpus_domain_treemap")
