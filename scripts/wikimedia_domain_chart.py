"""
Generate a six-panel chart of Wikimedia domain doc counts, on one shared log axis.

  Row 1: Wikipedia
  Row 2: Wikisource, Wikiquote, Wikinews
  Row 3: Wikibooks, Wikivoyage, Wikiversity

  Left panel of each row:  the dedicated spiders' document counts
  Right panel of each row: the same projects in Community-OSCAR, by year
  Legend:                  one row under the panels

Usage (run from the repository root):
    uv run --project scripts python scripts/wikimedia_domain_chart.py

Output (next to this script):
    scripts/wikimedia_domain_chart.png
"""

import csv
import math
import os
from collections import defaultdict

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
    centered_on_canvas_x,
)
from chart_lib.sources import oscar_year

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "wikimedia_domain_chart.png")

# The chart is placed at about 6.5 in (portrait page width), so the canvas is kept narrow: the smaller the canvas, the
# larger the text appears once it is scaled to the page (12 px on an 880 px canvas prints at about 6.4 pt).
# Every panel uses the same log scale: the same ticks (the decades, which sit at equal distances on a log axis), the same
# lower end, and the same panel height per decade, so bar heights are comparable across panels. Each row stops at the
# decade above its tallest bar (Wikipedia needs 1M, the other rows 10K), so the rows with smaller counts are shorter
# instead of showing empty space. The bars carry no value labels; the exact counts are given in the text.
LOG_LOWER = math.log10(0.5)  # a little under 1, so that a bar of 1 document is still visible
ROW_LOG_UPPER = {1: 6, 2: 4, 3: 4}  # log10 of the top of each row's axis: 1M, 10K, 10K
LOG_TICK_VALUES = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000]
LOG_TICK_TEXT = ["1", "10", "100", "1K", "10K", "100K", "1M"]

MARGIN = dict(t=105, b=130, l=85, r=20)
CANVAS_WIDTH = 880
# distance (px) from the left panel's axis to the centre of its rotated y-axis title
Y_TITLE_OFFSET = 58
CANVAS_HEIGHT = 1055

WIKIMEDIA_DOMAINS = [
    "wikipedia.org",
    "wikisource.org",
    "wikiquote.org",
    "wikinews.org",
    "wikibooks.org",
    "wikivoyage.org",
    "wikiversity.org",
]

GROUP_A = ["wikisource.org", "wikiquote.org", "wikinews.org"]
GROUP_B = ["wikibooks.org", "wikivoyage.org", "wikiversity.org"]

DEDICATED_SOURCE_DOMAINS = {
    "el_wikipedia": "wikipedia.org",
    "el_wikisource": "wikisource.org",
    "el_wikiquote": "wikiquote.org",
    "el_wikinews": "wikinews.org",
    "el_wikibooks": "wikibooks.org",
    "el_wikivoyage": "wikivoyage.org",
    "el_wikiversity": "wikiversity.org",
}

DOMAIN_DISPLAY_NAMES = {
    "wikipedia.org": "Wikipedia (el)",
    "wikisource.org": "Wikisource (el)",
    "wikiquote.org": "Wikiquote (el)",
    "wikinews.org": "Wikinews (el)",
    "wikibooks.org": "Wikibooks (el)",
    "wikivoyage.org": "Wikivoyage (el)",
    "wikiversity.org": "Wikiversity (el)",
}

# One colour per project: a green-to-blue run with warm accents, in the family of the other charts. The three projects
# that share a panel differ in both hue and lightness, so they stay apart in print.
DOMAIN_COLORS = {
    "wikipedia.org": "#1a6e3e",  # deep green
    "wikisource.org": "#4daf62",  # green
    "wikiquote.org": "#a8d672",  # lime
    "wikinews.org": "#0b4f6c",  # deep blue
    "wikibooks.org": "#2b8cbe",  # blue
    "wikivoyage.org": "#f5a623",  # amber
    "wikiversity.org": "#d1495b",  # rose
}


# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------


def load_data(path: str) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Return (dedicated-source doc counts by domain, Community-OSCAR doc counts by year and domain)."""
    dedicated: dict[str, int] = defaultdict(int)
    oscar: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            source = row["source"]
            domain = row["domain"]
            count = int(row["count"])

            if source in DEDICATED_SOURCE_DOMAINS:
                if domain == DEDICATED_SOURCE_DOMAINS[source]:
                    dedicated[domain] += count
            elif domain in WIKIMEDIA_DOMAINS and (year := oscar_year(source)) is not None:
                oscar[year][domain] += count

    return dict(dedicated), dict(oscar)


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------


def add_dedicated_bars(fig, domains, dedicated, row, col):
    sorted_domains = sorted(domains, key=lambda d: dedicated.get(d, 0))
    # "(el)" is in the panel titles
    labels = [DOMAIN_DISPLAY_NAMES[d].removesuffix(" (el)") for d in sorted_domains]
    values = [dedicated.get(d, 0) for d in sorted_domains]
    colors = [DOMAIN_COLORS[d] for d in sorted_domains]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=colors),
            hovertemplate="%{x}: %{y:,} docs<extra></extra>",
            showlegend=False,
        ),
        row=row,
        col=col,
    )


def add_wikipedia_oscar_bars(fig, wikipedia_by_year, years, row, col):
    domain = "wikipedia.org"
    fig.add_trace(
        go.Bar(
            name=DOMAIN_DISPLAY_NAMES[domain].removesuffix(" (el)"),
            x=years,
            y=wikipedia_by_year,
            marker_color=DOMAIN_COLORS[domain],
            hovertemplate="Wikipedia (el)<br>%{x}: %{y:,} docs<extra></extra>",
            showlegend=True,
            legendgroup=domain,
        ),
        row=row,
        col=col,
    )


def add_oscar_bars(fig, oscar, years, domains, row, col):
    for domain in domains:
        counts = [oscar[year].get(domain, 0) for year in years]
        y_plot = [v if v > 0 else None for v in counts]
        fig.add_trace(
            go.Bar(
                name=DOMAIN_DISPLAY_NAMES[domain].removesuffix(" (el)"),
                x=years,
                y=y_plot,
                marker_color=DOMAIN_COLORS[domain],
                hovertemplate=f"{DOMAIN_DISPLAY_NAMES[domain]}<br>%{{x}}: %{{y:,}} docs<extra></extra>",
                showlegend=True,
                legendgroup=domain,
            ),
            row=row,
            col=col,
        )


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(dedicated: dict[str, int], oscar: dict[str, dict[str, int]]) -> go.Figure:
    years = sorted(oscar)
    wikipedia_by_year = [oscar[year].get("wikipedia.org", 0) for year in years]

    fig = make_subplots(
        rows=3,
        cols=2,
        # wide enough for the bar names ("Wikiversity") to stay on one line
        column_widths=[0.31, 0.69],
        # the same height per decade in every row
        row_heights=[ROW_LOG_UPPER[row] - LOG_LOWER for row in (1, 2, 3)],
        # the right column needs no y-axis labels of its own, so the gap is small
        horizontal_spacing=0.04,
        vertical_spacing=0.128,
    )

    # Left column: dedicated sources
    add_dedicated_bars(fig, ["wikipedia.org"], dedicated, row=1, col=1)
    add_dedicated_bars(fig, GROUP_A, dedicated, row=2, col=1)
    add_dedicated_bars(fig, GROUP_B, dedicated, row=3, col=1)

    # Right column: Community-OSCAR by year
    add_wikipedia_oscar_bars(fig, wikipedia_by_year, years, row=1, col=2)
    add_oscar_bars(fig, oscar, years, GROUP_A, row=2, col=2)
    add_oscar_bars(fig, oscar, years, GROUP_B, row=3, col=2)

    total_dedicated = sum(dedicated.values())
    total_oscar = sum(v for year_counts in oscar.values() for v in year_counts.values())

    fig.update_layout(
        **base_layout(
            "Modern Greek Wikimedia Sources — Dedicated Sources vs. Community-OSCAR (el)<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>Deduplicated document counts &nbsp;|&nbsp; Dedicated sources: {total_dedicated:,} &nbsp;|&nbsp; "
            f"Community-OSCAR Wikimedia content: {total_oscar:,} ({len(years)} years)</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            barmode="group",
            bargap=0.1,
            legend=dict(
                title=dict(text="Project", font=dict(size=FONT_SIZE_LABEL)),
                font=dict(size=FONT_SIZE_LABEL),
                # one row under the panels, instead of a column that would take canvas width
                orientation="h",
                # centred on the canvas, not on the plot area
                x=centered_on_canvas_x(CANVAS_WIDTH, MARGIN),
                y=-0.09,
                xanchor="center",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.95)",
                bordercolor="#cccccc",
                borderwidth=1,
                tracegroupgap=2,
            ),
        )
    )

    # Left column: category x axes
    for row in (1, 2, 3):
        fig.update_xaxes(tickfont=dict(size=FONT_SIZE_LABEL), **PLAIN_AXIS, row=row, col=1)

    # Right column: year x axes
    for row in (1, 2, 3):
        fig.update_xaxes(
            tickmode="array",
            tickvals=years,
            tickfont=dict(size=FONT_SIZE_LABEL),
            title=dict(text="Year", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            **PLAIN_AXIS,
            row=row,
            col=2,
        )

    # All six panels: the same log y axis. Each row's left panel carries the tick labels; the right panel in that row has
    # the same scale and gridlines, so it only draws the gridlines. The axis titles are placed by add_headings, at one
    # fixed distance from the axis (Plotly's own placement follows the tick-label width, which differs between rows).
    for row in (1, 2, 3):
        for col in (1, 2):
            fig.update_yaxes(
                type="log",
                range=[LOG_LOWER, ROW_LOG_UPPER[row]],
                showticklabels=col == 1,
                tickfont=dict(size=FONT_SIZE_LABEL),
                tickvals=LOG_TICK_VALUES,
                ticktext=LOG_TICK_TEXT,
                **GRID_AXIS,
                row=row,
                col=col,
            )
    add_headings(fig)
    return fig


def add_headings(fig: go.Figure) -> None:
    """Label each row once (its projects), then each panel (its source), all aligned to the panel's left edge, and add
    each row's y-axis title at the same distance from its axis."""
    rows = [
        ("Wikipedia", "Dedicated Source"),
        ("Wikisource, Wikiquote & Wikinews", "Dedicated Sources"),
        ("Wikibooks, Wikivoyage & Wikiversity", "Dedicated Sources"),
    ]
    for row, (projects, dedicated_label) in enumerate(rows, start=1):
        left, right = fig.get_subplot(row, 1), fig.get_subplot(row, 2)
        top = left.yaxis.domain[1]
        for text, x, yshift, size in (
            (f"<b>{projects}</b>", left.xaxis.domain[0], 30, FONT_SIZE_AXIS_TITLE),
            (dedicated_label, left.xaxis.domain[0], 8, FONT_SIZE_LABEL),
            ("In Community-OSCAR, by Year", right.xaxis.domain[0], 8, FONT_SIZE_LABEL),
        ):
            fig.add_annotation(
                text=text,
                xref="paper",
                yref="paper",
                x=x,
                y=top,
                xanchor="left",
                yanchor="bottom",
                yshift=yshift,
                showarrow=False,
                font=dict(size=size),
            )
        fig.add_annotation(
            text="Documents (log scale)",
            xref="paper",
            yref="paper",
            x=left.xaxis.domain[0],
            y=(left.yaxis.domain[0] + left.yaxis.domain[1]) / 2,
            xanchor="center",
            yanchor="middle",
            xshift=-Y_TITLE_OFFSET,
            textangle=-90,
            showarrow=False,
            font=dict(size=FONT_SIZE_AXIS_TITLE),
        )


def main() -> None:
    dedicated, oscar = load_data(DOMAIN_COUNTS_CSV)
    save_figure(build_figure(dedicated, oscar), OUTPUT_PATH)


if __name__ == "__main__":
    main()
