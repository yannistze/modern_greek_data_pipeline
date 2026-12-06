"""
Generate file-based document processing pipeline outcome charts for all
file-based spider sources, reading stats from sentinel.jsonl files.

Each run × kind (inserted / dropped) is a separate trace so the legend
clearly shows e.g. "Run 1 — Inserted", "Run 1 — Dropped", etc.
Inserted bars use DarkMint (teal), dropped bars use OrRd (red/orange),
shaded light→dark across runs so earlier runs are lighter.

Charts produced (next to this script):
    hellenic_parliament_laws_sentinel_chart.png
    hellenic_parliament_plenary_sessions_sentinel_chart.png
    el_europarl_sentinel_chart.png          ← 2×2 subplots
    el_opus_sentinel_chart.png

Usage (run from the repository root):
    uv run --project scripts python scripts/sentinel_charts.py
"""

import glob
import json
import os
from typing import NamedTuple

import plotly.colors as pc
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import DATA_ROOT, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure

# ---------------------------------------------------------------------------
# Stage definitions — order, stat key, kind (inserted / dropped)
# ---------------------------------------------------------------------------

STAGES: list[tuple[str, str, str]] = [
    ("Items<br>Scraped", "item_scraped_count", "inserted"),
    ("Docs<br>Extracted", "pipeline/document_extraction/total_documents_extracted", "inserted"),
    (
        "Item: No<br>Extract. Docs",
        "pipeline/document_extraction/items_dropped_no_valid_docs",
        "dropped",
    ),
    ("Doc: Invalid<br>(Filtered)", "pipeline/document_extraction/documents_filtered", "dropped"),
    ("File: No Text<br>Extracted", "pipeline/file_content/content_empty", "dropped"),
    ("Skipped:<br>Duplicate", "pipeline/document_storage/documents_skipped_duplicate", "dropped"),
    ("Inserted<br>into DB", "pipeline/document_storage/documents_inserted_db", "inserted"),
]

STAGE_LABELS = [label for label, _, _ in STAGES]
STAGE_LABELS_FLAT = [label.replace("<br>", " ") for label, _, _ in STAGES]
STAGE_STAT_KEYS = [key for _, key, _ in STAGES]
STAGE_KINDS = [kind for _, _, kind in STAGES]


class Run(NamedTuple):
    stats: dict
    completed_date: str


# ---------------------------------------------------------------------------
# Color palettes — one shade per run, fixed teal (inserted) / red (dropped)
# ---------------------------------------------------------------------------


def sample_palette(scale: str, n: int) -> list[str]:
    """Sample n shades light→dark (stops 0.30–0.80)."""
    if n == 1:
        return list(pc.sample_colorscale(scale, [0.60]))
    stops = [0.30 + 0.50 * i / (n - 1) for i in range(n)]
    return list(pc.sample_colorscale(scale, stops))


def run_color(kind: str, run_idx: int, n_runs: int) -> str:
    scale = "Darkmint" if kind == "inserted" else "OrRd"
    return sample_palette(scale, n_runs)[run_idx]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_runs(source: str) -> list[Run]:
    """Return every run's stats and completion date for a source, oldest first."""
    pattern = f"{DATA_ROOT}/{source}/processed/**/*_sentinel.jsonl"
    sentinel_paths = sorted(glob.glob(pattern, recursive=True))
    if not sentinel_paths:
        raise FileNotFoundError(f"No sentinel found for {source}")
    runs = []
    for path in sentinel_paths:
        with open(path) as fh:
            sentinel = json.load(fh)
        runs.append(Run(sentinel.get("stats", {}), sentinel.get("crawl_completed_at", "")[:10]))
    return runs


def max_stat_value(runs: list[Run]) -> int:
    return max(
        (run.stats.get(key, 0) for run in runs for key in STAGE_STAT_KEYS),
        default=1,
    )


def runs_note(runs: list[Run]) -> str:
    latest = max(run.completed_date for run in runs)
    return f"{len(runs)} run{'s' if len(runs) > 1 else ''}, last {latest}"


# ---------------------------------------------------------------------------
# Core trace builder — one trace per run × kind
# ---------------------------------------------------------------------------


def add_grouped_bars(
    fig: go.Figure,
    runs: list[Run],
    flat_labels: bool = False,
    label_size: int = 8,
    legend_added: set | None = None,
    row: int | None = None,
    col: int | None = None,
) -> None:
    """Add two traces per run (inserted + dropped), using None for off-kind bars
    so Plotly keeps the grouped x-positions consistent across all traces."""
    if legend_added is None:
        legend_added = set()

    labels = STAGE_LABELS_FLAT if flat_labels else STAGE_LABELS
    subplot_position = dict(row=row, col=col) if row is not None else {}

    for run_idx, run in enumerate(runs):
        all_values = [run.stats.get(key, 0) for key in STAGE_STAT_KEYS]

        for kind in ("inserted", "dropped"):
            kind_label = "Inserted" if kind == "inserted" else "Dropped"
            trace_name = f"Run {run_idx + 1} ({run.completed_date}) — {kind_label}"

            # Only fill values for stages matching this kind; None elsewhere
            values: list[int | None] = [
                value if stage_kind == kind else None
                for value, stage_kind in zip(all_values, STAGE_KINDS, strict=False)
            ]
            text_values = [f"{v:,}" if (v is not None and v > 0) else "" for v in values]

            show_legend = trace_name not in legend_added
            if show_legend:
                legend_added.add(trace_name)

            fig.add_trace(
                go.Bar(
                    name=trace_name,
                    x=labels,
                    y=values,
                    marker=dict(color=run_color(kind, run_idx, len(runs)), line=dict(width=0)),
                    text=text_values,
                    textposition="outside",
                    textfont=dict(size=label_size, color="#333333"),
                    constraintext="none",
                    hovertemplate=f"<b>{trace_name}</b><br>%{{x}}: %{{y:,}}<extra></extra>",
                    legendgroup=trace_name,
                    showlegend=show_legend,
                ),
                **subplot_position,
            )


# ---------------------------------------------------------------------------
# Shared axis styling
# ---------------------------------------------------------------------------


def yaxis_style(title: bool = True, max_val: int = 0) -> dict:
    return dict(
        range=[0, max_val * 1.12],
        tickfont=dict(size=9),
        title_text="Pipeline Items" if title else "",
        showgrid=True,
        gridcolor="#ebebeb",
        gridwidth=1,
        linecolor="#cccccc",
        linewidth=1,
        tickformat=",",
    )


def xaxis_style(size: int = 10) -> dict:
    return dict(
        tickfont=dict(size=size),
        tickangle=0,
        showgrid=False,
        linecolor="#cccccc",
        linewidth=1,
    )


# ---------------------------------------------------------------------------
# Single-source chart
# ---------------------------------------------------------------------------


def build_single_chart(source: str, title: str) -> go.Figure:
    runs = load_runs(source)

    fig = go.Figure()
    add_grouped_bars(fig, runs, flat_labels=False, label_size=9)

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                f"<b>{title}</b>"
                f"<br><span style='font-size:12px;color:#555'>File-Based Document Processing Outcome</span>"
                f"<br><span style='font-size:11px;color:#999'>{runs_note(runs)}</span>"
            ),
            font=dict(size=15, color="#1a1a1a"),
            x=0.5,
            xanchor="center",
            y=0.97,
            yanchor="top",
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=1100,
        height=580,
        margin=dict(t=90, b=140, l=90, r=60),
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.22,
            font=dict(size=10),
            bgcolor="rgba(0,0,0,0)",
        ),
        bargap=0.25,
        bargroupgap=0.04,
    )
    fig.update_xaxes(**xaxis_style(10))
    fig.update_yaxes(**yaxis_style(title=True, max_val=max_stat_value(runs)))
    return fig


# ---------------------------------------------------------------------------
# Combined subplot chart
# ---------------------------------------------------------------------------


def build_subplot_chart(
    sources: list[tuple[str, str]],
    family_title: str,
    ncols: int = 2,
) -> go.Figure:
    nrows = (len(sources) + ncols - 1) // ncols

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[display for _, display in sources],
        vertical_spacing=0.10,
        horizontal_spacing=0.07,
    )

    legend_added: set = set()

    for idx, (source, display) in enumerate(sources):
        row = idx // ncols + 1
        col = idx % ncols + 1

        runs = load_runs(source)

        fig.layout.annotations[idx].update(
            text=f"<b>{display}</b><br><span style='font-size:9px;color:#666'>{runs_note(runs)}</span>",
            font=dict(size=12),
        )

        add_grouped_bars(
            fig,
            runs,
            flat_labels=True,
            label_size=7,
            legend_added=legend_added,
            row=row,
            col=col,
        )

        fig.update_yaxes(
            **yaxis_style(title=(col == 1), max_val=max_stat_value(runs)), row=row, col=col
        )
        fig.update_xaxes(**xaxis_style(size=9), row=row, col=col)

    fig.update_layout(
        barmode="group",
        title=dict(
            text=(
                f"<b>{family_title}</b>"
                f"<br><span style='font-size:13px;color:#555'>File-Based Document Processing Outcome</span>"
            ),
            font=dict(size=16, color="#1a1a1a"),
            x=0.5,
            xanchor="center",
            y=0.99,
            yanchor="top",
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=2000,
        height=1400,
        margin=dict(t=90, b=220, l=100, r=70),
        font=dict(family="Arial, sans-serif", size=10),
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.11,
            font=dict(size=10),
            bgcolor="rgba(0,0,0,0)",
            tracegroupgap=6,
        ),
        bargap=0.18,
        bargroupgap=0.02,
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    save_figure(
        build_single_chart("hellenic_parliament_laws", "Hellenic Parliament — Laws"),
        os.path.join(SCRIPTS_DIR, "hellenic_parliament_laws_sentinel_chart.png"),
    )
    save_figure(
        build_single_chart(
            "hellenic_parliament_plenary_sessions", "Hellenic Parliament — Plenary Sessions"
        ),
        os.path.join(SCRIPTS_DIR, "hellenic_parliament_plenary_sessions_sentinel_chart.png"),
    )
    save_figure(
        build_subplot_chart(
            sources=[
                ("el_europarl_adopted_texts", "Adopted Texts"),
                ("el_europarl_committee_documents", "Committee Documents"),
                ("el_europarl_documents", "Documents"),
                ("el_europarl_plenary_documents", "Plenary Documents"),
            ],
            family_title="European Parliament (el)",
        ),
        os.path.join(SCRIPTS_DIR, "el_europarl_sentinel_chart.png"),
    )
    save_figure(
        build_single_chart("el_opus", "OPUS (el)"),
        os.path.join(SCRIPTS_DIR, "el_opus_sentinel_chart.png"),
    )


if __name__ == "__main__":
    main()
