"""
Compare Community-OSCAR Modern Greek data (online, compressed) with our
deduplicated compressed corpus, grouped by year.

Usage (run from the repository root):
    HF_TOKEN=<token> uv run --project scripts python scripts/oscar_vs_processed_size_chart.py [/path/to/bert_vocab_corpus_sizes.csv]

Output (next to this script):
    scripts/oscar_vs_processed_size_chart.png
"""

import collections
import csv
import os
import sys

import plotly.graph_objects as go

from chart_lib.huggingface import fetch_el_size_by_year
from chart_lib.paths import CORPUS_SIZES_CSV, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_TITLE,
    centered_on_canvas_x,
)
from chart_lib.sources import oscar_year

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "oscar_vs_processed_size_chart.png")

ONLINE_COLOR = "#6dbfb8"
PROCESSED_COLOR = "#1a6b5e"

# The chart is placed at about 6.5 in (portrait page width), so the canvas is kept narrow: the smaller the canvas, the
# larger the text appears once it is scaled to the page (12 px on an 880 px canvas prints at about 6.4 pt).
CANVAS_WIDTH = 880
CANVAS_HEIGHT = 480
MARGIN = dict(t=55, b=115, l=85, r=20)


def to_gb(num_bytes: float) -> float:
    return num_bytes / 1024**3


def load_processed_gb_by_year(csv_path: str) -> dict[str, float]:
    """Return {year: compressed_gb} for the el_community_oscar_* sources in the corpus-sizes CSV."""
    year_bytes: dict[str, int] = collections.defaultdict(int)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            year = oscar_year(row["source"])
            if year is not None:
                year_bytes[year] += int(row["compressed_bytes"])
    return {year: to_gb(b) for year, b in year_bytes.items()}


def build_figure(online: dict[str, float], processed: dict[str, float]) -> go.Figure:
    years = sorted(set(online) | set(processed))

    online_vals = [online.get(year, 0.0) for year in years]
    processed_vals = [processed.get(year, 0.0) for year in years]
    max_val = max(max(online_vals), max(processed_vals))

    fig = go.Figure()
    for name, color, values in (
        ("Community-OSCAR (online)", ONLINE_COLOR, online_vals),
        ("Processed Community-OSCAR corpus", PROCESSED_COLOR, processed_vals),
    ):
        fig.add_trace(
            go.Bar(
                name=name,
                x=years,
                y=values,
                marker_color=color,
                # drawn by Plotly, so each label stays on its own bar
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=FONT_SIZE_LABEL, color="#111111"),
            )
        )

    fig.update_layout(
        title=dict(
            text="Community-OSCAR Modern Greek Subset: Online vs. Deduplicated Corpus",
            font=dict(size=FONT_SIZE_TITLE),
            x=0.5,
            xanchor="center",
            yref="container",
            # pinned to the top edge, instead of centred in a large top margin
            y=1 - 22 / CANVAS_HEIGHT,
            yanchor="top",
        ),
        font=dict(size=FONT_SIZE_LABEL),
        # never let Plotly shrink a label below the minimum
        uniformtext=dict(minsize=FONT_SIZE_LABEL, mode="show"),
        barmode="group",
        bargap=0.2,
        bargroupgap=0.04,
        xaxis=dict(
            title=dict(text="Year", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            type="category",
            tickfont=dict(size=FONT_SIZE_LABEL),
            showgrid=False,
            linecolor="black",
            linewidth=1,
        ),
        yaxis=dict(
            title=dict(text="Compressed Size (GB)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
            tickfont=dict(size=FONT_SIZE_LABEL),
            showgrid=True,
            gridcolor="#e0e0e0",
            linecolor="black",
            linewidth=1,
            range=[0, max_val * 1.12],  # headroom for the labels above the tallest bar
        ),
        legend=dict(
            orientation="h",  # one row under the plot, centred on the canvas
            xanchor="center",
            x=centered_on_canvas_x(CANVAS_WIDTH, MARGIN),
            yanchor="top",
            y=-0.2,
            font=dict(size=FONT_SIZE_LABEL),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="#cccccc",
            borderwidth=1,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
        margin=MARGIN,
    )
    return fig


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CORPUS_SIZES_CSV

    print("Fetching OSCAR data from HuggingFace...")
    year_bytes, _ = fetch_el_size_by_year()
    online = {year: to_gb(b) for year, b in year_bytes.items()}
    print(f"  OSCAR years: {sorted(online)}\n")

    print("Loading our deduplicated corpus sizes from CSV...")
    processed = load_processed_gb_by_year(csv_path)
    print(f"  Our years: {sorted(processed)}\n")

    print(f"{'Year':<6}  {'OSCAR (GB)':>12}  {'Ours (GB)':>10}  {'Reduction':>10}")
    print("-" * 46)
    for year in sorted(set(online) | set(processed)):
        online_gb = online.get(year, 0.0)
        processed_gb = processed.get(year, 0.0)
        reduction = f"−{(1 - processed_gb / online_gb) * 100:.1f}%" if online_gb > 0 else "n/a"
        print(f"{year:<6}  {online_gb:>12.2f}  {processed_gb:>10.2f}  {reduction:>10}")

    save_figure(build_figure(online, processed), OUTPUT_PATH)


if __name__ == "__main__":
    main()
