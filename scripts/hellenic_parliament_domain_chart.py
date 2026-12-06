"""
Generate a two-panel hellenicparliament.gr domain distribution chart.

  Left panel:  Dedicated parliament spiders — horizontal bar, DarkMint
  Right panel: Community-OSCAR by year — vertical bar, DarkMint

Usage (run from the repository root):
    uv run --project scripts python scripts/hellenic_parliament_domain_chart.py [/path/to/corpus_source_domain_counts.csv]

Output (next to this script):
    scripts/hellenic_parliament_domain_chart.png
"""

import csv
import os
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import DOMAIN_COUNTS_CSV, SCRIPTS_DIR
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

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "hellenic_parliament_domain_chart.png")

# Canvas: the margins are only as wide as their content needs (the left one holds the bar names "Plenary Sessions").
# Narrower is better, since the chart is scaled to the page width and a smaller canvas makes the text larger there.
PLOT_WIDTH = 815
PLOT_HEIGHT = 240
MARGIN = dict(t=85, b=62, l=120, r=25)
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]

DOMAIN = "hellenicparliament.gr"
PARLIAMENT_SOURCE_PREFIX = "hellenic_parliament_"


# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------


def load_data(path: str) -> tuple[dict[str, int], dict[str, int]]:
    """Return (counts by dedicated parliament source, Community-OSCAR counts by year) for hellenicparliament.gr."""
    parliament: dict[str, int] = {}
    oscar_by_year: dict[str, int] = {}

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["domain"] != DOMAIN:
                continue
            source = row["source"]
            count = int(row["count"])
            year = oscar_year(source)
            if year:
                oscar_by_year[year] = oscar_by_year.get(year, 0) + count
            elif source.startswith(PARLIAMENT_SOURCE_PREFIX):
                parliament[source] = parliament.get(source, 0) + count

    return parliament, oscar_by_year


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(parliament: dict[str, int], oscar_by_year: dict[str, int]) -> go.Figure:
    total_parliament = sum(parliament.values())
    total_oscar = sum(oscar_by_year.values())
    total = total_parliament + total_oscar

    # Left panel: dedicated parliament spiders, ascending (largest at top)
    parliament_sorted = sorted(parliament.items(), key=lambda item: item[1])
    # The panel title already says "Parliament", so the bar names drop the repeated "Hellenic Parliament — ".
    left_labels = [
        display_name(source).removeprefix("Hellenic Parliament — ")
        for source, _ in parliament_sorted
    ]
    left_values = [count for _, count in parliament_sorted]
    left_colors = [darkmint_color(i, len(left_labels)) for i in range(len(left_labels))]

    # Right panel: Community-OSCAR by year, chronological
    years = sorted(oscar_by_year)
    year_values = [oscar_by_year[year] for year in years]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}]],
        column_widths=[0.38, 0.62],
        subplot_titles=[
            "Dedicated Parliament Sources",
            "Community-OSCAR by Year",
        ],
        horizontal_spacing=0.10,
    )

    # Left: horizontal bar
    fig.add_trace(
        go.Bar(
            x=left_values,
            y=left_labels,
            orientation="h",
            marker=dict(color=left_colors),
            text=[f"{v:,}" for v in left_values],
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(
                size=FONT_SIZE_LABEL, color=[readable_text_color(c) for c in left_colors]
            ),
            hovertemplate="%{y}: %{text} docs<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Right: vertical bar, Darkmint continuous
    fig.add_trace(
        go.Bar(
            x=years,
            y=year_values,
            marker=dict(
                color=year_values,
                colorscale="Darkmint",
                showscale=False,
            ),
            text=[f"{v:,}" for v in year_values],
            textposition="outside",
            textfont=dict(size=FONT_SIZE_LABEL),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        **base_layout(
            f"hellenicparliament.gr — Doc Distribution Across Corpus Sources<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>Deduplicated across sources &nbsp;|&nbsp; Total: {total:,} docs &nbsp;|&nbsp; "
            f"Parliament sources: {total_parliament:,} &nbsp;|&nbsp; "
            f"Community-OSCAR: {total_oscar:,}</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            showlegend=False,
        )
    )
    style_panel_titles(fig)

    fig.update_xaxes(
        title=dict(text="Doc Count", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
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
        title=dict(text="Doc Count", font=dict(size=FONT_SIZE_AXIS_TITLE)),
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
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DOMAIN_COUNTS_CSV
    parliament, oscar_by_year = load_data(csv_path)

    print(f"Parliament spiders: {parliament}")
    print(f"Oscar by year: {oscar_by_year}")

    save_figure(build_figure(parliament, oscar_by_year), OUTPUT_PATH)


if __name__ == "__main__":
    main()
