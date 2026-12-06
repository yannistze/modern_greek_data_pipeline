"""
Generate a two-panel corpus-size chart from bert_vocab_corpus_sizes.csv.

  Left panel:  Non-OSCAR sources — horizontal bar, log scale, DarkMint
  Right panel: Community-OSCAR by year — vertical bar, DarkMint

Usage (run from the repository root):
    uv run --project scripts python scripts/corpus_size_chart.py [/path/to/bert_vocab_corpus_sizes.csv]

Output (next to this script):
    scripts/corpus_size_chart.png
"""

import csv
import os
import sys
from typing import NamedTuple

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import CORPUS_SIZES_CSV, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    GRID_AXIS,
    PLAIN_AXIS,
    base_layout,
    darkmint_color,
    readable_text_color,
    style_panel_titles,
)
from chart_lib.sources import display_name, oscar_year

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "corpus_size_chart.png")
OSCAR_FAMILY = "Community-OSCAR"

# Canvas: the long bar names are broken over two lines (see two_line_label), so the left margin only has to hold the
# widest line ("Greek Government Gazette"), and each bar is tall enough for two lines of text (about 35 px). The rest
# of the margins are only as wide as their content needs. Narrower is better, since the chart is scaled to the page
# width and a smaller canvas makes the text larger there: 12 px on this 1070 px canvas prints at about 5.2 pt at 6.5 in.
PLOT_WIDTH = 860
PLOT_HEIGHT = 600
MARGIN = dict(t=85, b=65, l=180, r=30)
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]

# Source-name prefix -> source family (first matching prefix wins).
FAMILY_BY_PREFIX = {
    "el_community_oscar": OSCAR_FAMILY,
    "el_opus": "OPUS",
    "el_europarl": "European Parliament (Open Data)",
    "el_wikipedia": "Wikimedia",
    "el_wikibooks": "Wikimedia",
    "el_wikinews": "Wikimedia",
    "el_wikiquote": "Wikimedia",
    "el_wikisource": "Wikimedia",
    "el_wikiversity": "Wikimedia",
    "el_wikivoyage": "Wikimedia",
    "hellenic_parliament": "Hellenic Parliament",
    "gov_et": "Greek Government Gazette (el)",
    "el_ert_archive": "ERT Archive",
}


class SourceSize(NamedTuple):
    source: str
    label: str
    decompressed_gb: float
    family: str


def family_of(source: str) -> str:
    for prefix, family in FAMILY_BY_PREFIX.items():
        if source.startswith(prefix):
            return family
    return "Other"


def two_line_label(label: str) -> str:
    """Split a name of the form "Family — Source" over two lines, family above source. The line break replaces the dash,
    and the left margin no longer has to hold the whole name."""
    family, separator, source = label.partition(" — ")
    return f"{family}<br>{source}" if separator else label


def format_size(gb: float) -> str:
    if gb >= 1:
        return f"{gb:.1f} GB"
    mb = gb * 1024
    if mb >= 1:
        return f"{mb:.0f} MB"
    return f"{mb * 1024:.0f} KB"


# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------


def load_corpus_sizes(path: str) -> list[SourceSize]:
    with open(path, newline="") as fh:
        return [
            SourceSize(
                source=row["source"],
                label=display_name(row["source"]),
                decompressed_gb=int(row["decompressed_bytes"]) / 1024**3,
                family=family_of(row["source"]),
            )
            for row in csv.DictReader(fh)
        ]


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(sizes: list[SourceSize]) -> go.Figure:
    total_gb = sum(s.decompressed_gb for s in sizes)

    # Left panel: non-OSCAR sources, ascending so the largest is at the top of the h-bar.
    # Darkmint by size rank: smallest -> lightest, largest -> darkest.
    non_oscar = sorted(
        (s for s in sizes if s.family != OSCAR_FAMILY),
        key=lambda s: s.decompressed_gb,
    )
    left_labels = [two_line_label(s.label) for s in non_oscar]
    left_values = [s.decompressed_gb for s in non_oscar]
    left_colors = [darkmint_color(i, len(non_oscar)) for i in range(len(non_oscar))]

    # Right panel: Community-OSCAR by year, Darkmint via continuous colorscale
    oscar_gb_by_year: dict[str, float] = {}
    for s in sizes:
        year = oscar_year(s.source)
        if year:
            oscar_gb_by_year[year] = oscar_gb_by_year.get(year, 0) + s.decompressed_gb
    years = sorted(oscar_gb_by_year)
    year_values = [oscar_gb_by_year[year] for year in years]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}]],
        column_widths=[0.44, 0.56],
        subplot_titles=[
            "Non-OSCAR Sources (log scale)",
            "Community-OSCAR Modern Greek Subset by Year",
        ],
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Bar(
            x=left_values,
            y=left_labels,
            orientation="h",
            marker=dict(color=left_colors),
            text=[format_size(v) for v in left_values],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(
                size=FONT_SIZE_LABEL, color=[readable_text_color(c) for c in left_colors]
            ),
            hovertemplate="%{y}: %{text}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=years,
            y=year_values,
            marker=dict(
                color=year_values,
                colorscale="Darkmint",
                showscale=False,
            ),
            text=[f"{v:.0f}" for v in year_values],  # the axis title already gives the unit, GB
            textposition="outside",
            textfont=dict(size=FONT_SIZE_LABEL),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        **base_layout(
            "Modern Greek NLP Corpus — Source Composition and Size<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>Deduplicated &nbsp;|&nbsp; Total decompressed size: {total_gb:.0f} GB &nbsp;|&nbsp; "
            f"{len(sizes)} sources</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            showlegend=False,
        )
    )
    style_panel_titles(fig)

    fig.update_xaxes(
        type="log",
        title=dict(text="Decompressed Size", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        tickfont=dict(size=FONT_SIZE_LABEL),
        # A gridline at every decade, but a label only at every second one: at 12 px, neighbouring labels would touch.
        tickvals=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10],
        ticktext=["100 B", "", "10 KB", "", "1 MB", "", "100 MB", "", "10 GB"],
        range=[-7, 1],
        **GRID_AXIS,  # value axis of the horizontal bars
        row=1,
        col=1,
    )
    fig.update_yaxes(tickfont=dict(size=FONT_SIZE_LABEL), **PLAIN_AXIS, row=1, col=1)
    fig.update_xaxes(
        tickmode="array",
        tickvals=years,
        tickfont=dict(size=FONT_SIZE_LABEL),
        title=dict(text="Year", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        **PLAIN_AXIS,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title=dict(text="Decompressed Size (GB)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        range=[0, max(year_values) * 1.22],
        row=1,
        col=2,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CORPUS_SIZES_CSV
    sizes = load_corpus_sizes(csv_path)

    total_gb = sum(s.decompressed_gb for s in sizes)
    oscar_gb = sum(s.decompressed_gb for s in sizes if s.family == OSCAR_FAMILY)
    print(f"Loaded {len(sizes)} sources — total {total_gb:.0f} GB decompressed")
    print(f"{OSCAR_FAMILY}: {oscar_gb:.0f} GB ({100 * oscar_gb / total_gb:.1f}%)\n")

    save_figure(build_figure(sizes), OUTPUT_PATH)


if __name__ == "__main__":
    main()
