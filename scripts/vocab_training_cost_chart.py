"""
Generate a three-panel training-time chart of the trained vocabularies from each
run's run_config.json.

One panel per vocabulary size (35k / 50k / 75k), with a shared y-axis. In every panel
the x-axis is the number of stratified documents the vocabulary was trained on (log
scale) and the y-axis is the training time in minutes (log scale). One line per
(implementation, algorithm): HF tokenizers / SentencePiece x BPE / Unigram. Colour and
marker show the implementation, and a dashed line shows Unigram. Unigram was only
trained up to 250k documents, SentencePiece BPE up to 2M, and only HF tokenizers BPE
on the full stratified corpus ("Full").

The fragmentation / training-time trade-off for the same runs is plotted by
vocab_cost_fragmentation_chart.py; both read the runs with `chart_lib.vocab_runs.load_runs`.

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_training_cost_chart.py [/path/to/models/runtime]

Output (next to this script):
    scripts/vocab_training_cost_chart.png
"""

import math
import os
import sys

import plotly.graph_objects as go

from chart_lib.paths import MODELS_RUNTIME_DIR, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    GRID_AXIS,
    base_layout,
    style_panel_titles,
)
from chart_lib.vocab_runs import (
    FULL_CORPUS_DOCS,
    IMPLEMENTATIONS,
    SERIES,
    VOCAB_SIZES,
    load_runs,
    vocab_size_panels,
)

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "vocab_training_cost_chart.png")

DOC_TICKS = [100_000, 250_000, 500_000, 1_000_000, 2_000_000, FULL_CORPUS_DOCS]
TIME_TICKS = [1, 2, 5, 10, 20, 50]
GREY = "#6b6b6b"

MARGIN = dict(t=85, b=115, l=75, r=15)
PLOT_WIDTH = 920
PLOT_HEIGHT = 340
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]
KEY_TOP_PX = 68  # distance from the bottom of the plot to the top of the keys
LINE_WIDTH = 2.5
MARKER_SIZE = 9


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def key_box(title: str, x: float, anchor: str) -> dict:
    """Layout for one boxed legend, placed under the plot."""
    return dict(
        title=dict(text=f"&nbsp;<b>{title}</b>&nbsp;&nbsp;", font=dict(size=FONT_SIZE_LABEL)),
        orientation="h",
        x=x,
        y=-KEY_TOP_PX / PLOT_HEIGHT,
        yanchor="top",
        xanchor=anchor,
        font=dict(size=FONT_SIZE_LABEL),
        bordercolor="#555555",
        borderwidth=1,
        bgcolor="white",
        itemsizing="trace",
        itemwidth=30,
    )


def build_figure(runs: list[dict]) -> go.Figure:
    fig = vocab_size_panels()

    for (engine, model_type), (label, color, symbol, dash) in SERIES.items():
        series = [r for r in runs if r["engine"] == engine and r["model_type"] == model_type]
        for col, vocab in enumerate(VOCAB_SIZES, start=1):
            line = sorted((r for r in series if r["vocab_size"] == vocab), key=lambda r: r["docs"])
            fig.add_trace(
                go.Scatter(
                    x=[r["docs"] for r in line],
                    y=[r["minutes"] for r in line],
                    mode="lines+markers",
                    name=label,
                    showlegend=False,
                    line=dict(color=color, dash=dash, width=LINE_WIDTH),
                    marker=dict(
                        size=MARKER_SIZE,
                        color=color,
                        symbol=symbol,
                        line=dict(color="white", width=1),
                    ),
                    text=[r["sample_label"] for r in line],
                    hovertemplate=f"{label}, {vocab // 1000}k<br>%{{text}} docs: %{{y:.1f}} min<extra></extra>",
                ),
                row=1,
                col=col,
            )

    # Two keys, one per encoding: implementation (colour and marker) and algorithm (line style).
    for name, color, symbol in IMPLEMENTATIONS.values():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                legend="legend",
                marker=dict(size=MARKER_SIZE + 2, color=color, symbol=symbol),
            )
        )
    for name, dash in (("BPE", "solid"), ("Unigram", "dash")):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name=name,
                legend="legend2",
                line=dict(color=GREY, width=LINE_WIDTH, dash=dash),
            )
        )

    fig.update_layout(
        **base_layout(
            "Vocabulary Training Time by Training Documents",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            legend=key_box("Implementation", 0.49, "right"),
            legend2=key_box("Algorithm", 0.51, "left"),
        )
    )
    style_panel_titles(fig)
    fig.update_xaxes(
        type="log",
        tickvals=DOC_TICKS,
        ticktext=["100k", "250k", "500k", "1M", "2M", "Full"],
        range=[math.log10(75_000), math.log10(1.3e7)],
        tickfont=dict(size=FONT_SIZE_LABEL),
        minor=dict(showgrid=False),
        title=dict(text="Training Documents (log scale)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        **GRID_AXIS,
    )
    fig.update_yaxes(
        type="log",
        tickvals=TIME_TICKS,
        ticktext=[str(t) for t in TIME_TICKS],
        range=[math.log10(0.6), math.log10(90)],
        tickfont=dict(size=FONT_SIZE_LABEL),
        minor=dict(showgrid=False),
        **GRID_AXIS,
    )
    fig.update_yaxes(
        title=dict(text="Training Time (minutes, log scale)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        col=1,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    runtime_dir = sys.argv[1] if len(sys.argv) > 1 else MODELS_RUNTIME_DIR
    save_figure(build_figure(load_runs(runtime_dir)), OUTPUT_PATH)
