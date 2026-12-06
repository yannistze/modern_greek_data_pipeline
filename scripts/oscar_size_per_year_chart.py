"""
Calculate compressed GB of Modern Greek (el) data per year in community-oscar,
and produce a bar chart suitable for publication.

Covers both el/ (raw text, present in 2023-40 and 2024-10) and
el_meta/ (metadata+text, all other weeks). Sizes are LFS file sizes
(compressed .zst); decompressed is typically 3-5x larger.

Usage (run from the repository root):
    HF_TOKEN=<token> uv run --project scripts python scripts/oscar_size_per_year_chart.py

Output (next to this script):
    scripts/oscar_size_per_year_chart.png
"""

import os

import plotly.graph_objects as go

from chart_lib.huggingface import fetch_el_size_by_year
from chart_lib.paths import SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_TITLE,
    GRID_AXIS,
    PLAIN_AXIS,
)

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "oscar_size_per_year_chart.png")


def print_table(year_bytes: dict[str, int], year_files: dict[str, int]) -> None:
    print(f"\n{'Year':<6} {'GB (compressed)':>18} {'Files':>8}")
    print("-" * 36)
    for year in sorted(year_bytes):
        gb = year_bytes[year] / 1024**3
        print(f"{year:<6} {gb:>18.2f} {year_files[year]:>8}")
    print("-" * 36)
    total_gb = sum(year_bytes.values()) / 1024**3
    print(f"{'TOTAL':<6} {total_gb:>18.2f} {sum(year_files.values()):>8}")
    print("\nNote: compressed (.zst). Decompressed ~3-5x larger.")


def build_figure(year_bytes: dict[str, int]) -> go.Figure:
    years = sorted(year_bytes)
    values = [year_bytes[year] / 1024**3 for year in years]

    fig = go.Figure(
        go.Bar(
            x=years,
            y=values,
            marker=dict(
                color=values,
                colorscale="Darkmint",
                showscale=False,
            ),
            text=[f"{v:.1f}" for v in values],
            textposition="outside",
            textfont=dict(size=FONT_SIZE_LABEL),
        )
    )

    fig.update_layout(
        title=dict(
            text="Community-OSCAR: Modern Greek (el) Corpus Size Progression per Year",
            font=dict(size=FONT_SIZE_TITLE),
            x=0.5,
        ),
        xaxis=dict(
            title=dict(text="Year", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            tickmode="array",
            tickvals=years,
            tickfont=dict(size=FONT_SIZE_LABEL),
        ),
        yaxis=dict(
            title=dict(text="Compressed Size (GB)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            tickfont=dict(size=FONT_SIZE_LABEL),
            range=[0, max(values) * 1.18],
        ),
        font=dict(size=FONT_SIZE_LABEL),
        plot_bgcolor="white",
        paper_bgcolor="white",
        bargap=0.3,
        margin=dict(t=80, b=60, l=70, r=40),
        width=900,
        height=520,
    )

    fig.update_xaxes(**PLAIN_AXIS)
    fig.update_yaxes(**GRID_AXIS)
    return fig


def main() -> None:
    year_bytes, year_files = fetch_el_size_by_year()
    print_table(year_bytes, year_files)
    save_figure(build_figure(year_bytes), OUTPUT_PATH)


if __name__ == "__main__":
    main()
