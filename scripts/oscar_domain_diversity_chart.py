"""
Generate a two-panel Community-OSCAR domain diversity & concentration chart.

  Panel (a): Distinct contributing domains by year — vertical bar, DarkMint
  Panel (b): Largest-domain share of retained documents by year — line + markers

2020-2024 aggregate the year's quarterly Community-OSCAR releases: domain
counts are deduplicated across quarters, document counts are summed. 2023
(missing Q3) and 2024 (missing Q4, at time of collection) are partial-year
aggregates and are flagged in the chart footnote.

Usage (run from the repository root):
    uv run --project scripts python scripts/oscar_domain_diversity_chart.py [/path/to/corpus_source_domain_counts.csv]

Output (next to this script):
    scripts/oscar_domain_diversity_chart.png
"""

import csv
import os
import sys
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import DOMAIN_COUNTS_CSV, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    GRID_AXIS,
    base_layout,
    darkmint_at,
    style_panel_titles,
)
from chart_lib.sources import oscar_year

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "oscar_domain_diversity_chart.png")

# Years whose OSCAR figures are aggregated from quarterly releases, and are
# partial (missing at least one quarter) rather than a full four-quarter year.
PARTIAL_YEARS = {"2023", "2024"}

LINE_COLOR = darkmint_at(0.75)  # a single dark-mint accent

# Per-year label placement for panel (b), chosen so labels clear the line and each other.
# 2014-2018 (rise and peak), then 2019-2024.
LINE_LABEL_POSITIONS = [
    *("middle right", "top left", "top left", "top center", "top right"),
    *("top right", "top center", "bottom center", "top center", "bottom center", "top center"),
]

MARGIN = dict(t=95, b=70, l=75, r=25)
PLOT_WIDTH = 940
PLOT_HEIGHT = 440
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]


# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------


def load_data(path: str) -> tuple[dict[str, set[str]], dict[str, int], dict[str, tuple[str, int]]]:
    """Return (year -> distinct domains, year -> total docs, year -> (largest domain, its docs))."""
    year_domains: dict[str, set[str]] = defaultdict(set)
    year_total: dict[str, int] = defaultdict(int)
    year_domain_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            year = oscar_year(row["source"])
            if year is None:
                continue
            domain = row["domain"]
            count = int(row["count"])
            year_domains[year].add(domain)
            year_total[year] += count
            year_domain_counts[year][domain] += count

    year_largest = {
        year: max(domain_counts.items(), key=lambda item: item[1])
        for year, domain_counts in year_domain_counts.items()
    }
    return dict(year_domains), dict(year_total), year_largest


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def largest_domain_share(
    year_total: dict[str, int], year_largest: dict[str, tuple[str, int]], year: str
) -> float:
    """Percentage of the year's retained docs that come from its largest domain."""
    return 100 * year_largest[year][1] / year_total[year] if year_total[year] else 0.0


def build_figure(
    year_domains: dict[str, set[str]],
    year_total: dict[str, int],
    year_largest: dict[str, tuple[str, int]],
) -> go.Figure:
    years = sorted(year_domains)

    domain_counts = [len(year_domains[year]) for year in years]
    shares = [largest_domain_share(year_total, year_largest, year) for year in years]
    largest_names = [year_largest[year][0] for year in years]

    # x-axis tick labels: flag aggregated/partial years with an asterisk
    tick_labels = [f"{year}<sup>*</sup>" if year in PARTIAL_YEARS else year for year in years]

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}]],
        column_widths=[0.5, 0.5],
        subplot_titles=[
            "(a) Distinct Contributing Domains by Year",
            "(b) Largest-Domain Share by Year",
        ],
        horizontal_spacing=0.10,
    )

    # Panel (a): vertical bar, Darkmint continuous by value
    fig.add_trace(
        go.Bar(
            x=years,
            y=domain_counts,
            marker=dict(
                color=domain_counts,
                colorscale="Darkmint",
                showscale=False,
            ),
            text=[f"{v / 1000:.0f}k" for v in domain_counts],  # thousands: narrower than "151,832"
            textposition="outside",
            textfont=dict(size=FONT_SIZE_LABEL),
            cliponaxis=False,
            hovertemplate="%{x}: %{y:,} domains<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Panel (b): line + markers
    fig.add_trace(
        go.Scatter(
            x=years,
            y=shares,
            mode="lines+markers+text",
            line=dict(color=LINE_COLOR, width=2.5),
            marker=dict(color=LINE_COLOR, size=8),
            text=[f"{v:.1f}%" for v in shares],
            textposition=LINE_LABEL_POSITIONS,
            textfont=dict(size=FONT_SIZE_LABEL),
            customdata=largest_names,
            hovertemplate="%{x}: %{y:.1f}%%<br>largest domain: %{customdata}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    total_domains_all = len(set().union(*year_domains.values()))

    fig.update_layout(
        **base_layout(
            "Annual Community-OSCAR Domain Diversity and Concentration, 2014–2024<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>{total_domains_all:,} distinct domains observed across all years</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            showlegend=False,
        )
    )
    style_panel_titles(fig)
    # never auto-shrink value labels
    fig.update_layout(uniformtext=dict(minsize=FONT_SIZE_LABEL, mode="show"))

    for col, y_title, y_max in (
        (1, "Number of Distinct Domains", max(domain_counts) * 1.18),
        (2, "Largest-Domain Share of Retained Docs (%)", max(shares) * 1.20),
    ):
        fig.update_xaxes(
            tickmode="array",
            tickvals=years,
            ticktext=tick_labels,
            tickfont=dict(size=FONT_SIZE_LABEL),
            tickangle=-45,
            title=dict(text="Year", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            showgrid=False,
            linecolor="black",
            linewidth=1,
            row=1,
            col=col,
        )
        fig.update_yaxes(
            title=dict(text=y_title, font=dict(size=FONT_SIZE_AXIS_TITLE)),
            tickfont=dict(size=FONT_SIZE_LABEL),
            **GRID_AXIS,
            range=[0, y_max],
            row=1,
            col=col,
        )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DOMAIN_COUNTS_CSV
    year_domains, year_total, year_largest = load_data(csv_path)

    print(f"{'Year':<6} {'Domains':>10} {'Total Docs':>14}  {'Largest Domain':<24} {'Share':>7}")
    print("-" * 66)
    for year in sorted(year_domains):
        domain, _ = year_largest[year]
        share = largest_domain_share(year_total, year_largest, year)
        flag = "*" if year in PARTIAL_YEARS else ""
        print(
            f"{year + flag:<6} {len(year_domains[year]):>10,} {year_total[year]:>14,}  {domain:<24} {share:>6.2f}%"
        )

    save_figure(build_figure(year_domains, year_total, year_largest), OUTPUT_PATH)


if __name__ == "__main__":
    main()
