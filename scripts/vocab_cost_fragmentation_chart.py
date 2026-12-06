"""
Generate a three-panel chart of held-out fragmentation against vocabulary training
time for all trained vocabularies, from each run's run_config.json and the held-out
evaluation.json.

One panel per vocabulary size (35k / 50k / 75k), with shared axes. In every panel the
x-axis is the training time in minutes (log scale) and the y-axis is the held-out
tokens-per-word (lower = less fragmentation). One marker per run. Colour and marker
show the implementation (HF tokenizers / SentencePiece); a filled marker is BPE and an
open marker is Unigram.

Training time by vocabulary size and training documents is plotted by
vocab_training_cost_chart.py; both read the runs with `chart_lib.vocab_runs.load_runs`.

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_cost_fragmentation_chart.py [/path/to/models/runtime]

Output (next to this script):
    scripts/vocab_cost_fragmentation_chart.png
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
    ALGORITHMS,
    IMPLEMENTATIONS,
    VOCAB_SIZES,
    load_runs,
    vocab_size_panels,
)

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "vocab_cost_fragmentation_chart.png")

TIME_TICKS = [1, 2, 5, 10, 20, 50]

MARGIN = dict(t=85, b=125, l=75, r=20)
PLOT_WIDTH = 830
PLOT_HEIGHT = 330
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]
KEY_TOP_PX = 66  # distance from the bottom of the plot to the top of the keys
MARKER_SIZE = 13


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def glyph(symbol: str, color: str, size: int = 18) -> str:
    """A coloured marker glyph, for the keys under the plot."""
    return f'<span style="color:{color};font-size:{size}px">{symbol}</span>'


def build_figure(runs: list[dict]) -> go.Figure:
    fig = vocab_size_panels()

    for col, vocab in enumerate(VOCAB_SIZES, start=1):
        for engine, (name, color, marker) in IMPLEMENTATIONS.items():
            for model_type, (algorithm, _) in ALGORITHMS.items():
                series = [
                    r
                    for r in runs
                    if r["engine"] == engine
                    and r["model_type"] == model_type
                    and r["vocab_size"] == vocab
                ]
                filled = model_type == "bpe"
                label = f"{name} {algorithm}"
                fig.add_trace(
                    go.Scatter(
                        x=[r["minutes"] for r in series],
                        y=[r["tokens_per_word"] for r in series],
                        mode="markers",
                        name=label,
                        showlegend=False,
                        marker=dict(
                            size=MARKER_SIZE,
                            symbol=marker,
                            opacity=1,
                            color=color if filled else "white",
                            line=dict(color="white" if filled else color, width=1 if filled else 2),
                        ),
                        customdata=[r["sample_label"] for r in series],
                        hovertemplate=(
                            f"{label}, {vocab // 1000}k<br>%{{customdata}} docs: "
                            "%{y:.4f} tokens/word, %{x:.1f} min<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=col,
                )

    # Two keys, one per encoding, drawn with the markers as they appear in the panels.
    hf, sp = IMPLEMENTATIONS["hf_tokenizers"][1], IMPLEMENTATIONS["sentencepiece"][1]
    gap = "&nbsp;&nbsp;&nbsp;"

    def key(text: str, x: float, anchor: str) -> None:
        fig.add_annotation(
            x=x,
            xref="paper",
            y=-KEY_TOP_PX / PLOT_HEIGHT,
            yref="paper",
            showarrow=False,
            xanchor=anchor,
            yanchor="top",
            text=text,
            font=dict(size=FONT_SIZE_LABEL),
            bordercolor="#555555",
            borderwidth=1,
            borderpad=7,
            bgcolor="white",
        )

    key(
        f"<b>Implementation</b>{gap}{glyph('●', hf)}&nbsp;HF tokenizers{gap}{glyph('◆', sp)}&nbsp;SentencePiece",
        0.49,
        "right",
    )
    key(
        f"<b>Algorithm</b>{gap}{glyph('●', hf)}{glyph('◆', sp)}&nbsp;BPE (filled)"
        f"{gap}{glyph('○', hf)}{glyph('◇', sp)}&nbsp;Unigram (open)",
        0.51,
        "left",
    )

    fig.update_layout(
        **base_layout(
            "Held-Out Fragmentation Against Vocabulary Training Time",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
        )
    )
    # the panel titles
    style_panel_titles(fig, dict(yref="paper", y=1))
    fig.update_xaxes(
        type="log",
        range=[math.log10(0.6), math.log10(90)],
        tickvals=TIME_TICKS,
        ticktext=[str(t) for t in TIME_TICKS],
        tickfont=dict(size=FONT_SIZE_LABEL),
        minor=dict(showgrid=False),
        title=dict(text="Training Time (minutes, log scale)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        **GRID_AXIS,
    )
    fig.update_yaxes(tickfont=dict(size=FONT_SIZE_LABEL), **GRID_AXIS)
    fig.update_yaxes(
        title=dict(text="Subword Tokens per Unit (held-out)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        col=1,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    runtime_dir = sys.argv[1] if len(sys.argv) > 1 else MODELS_RUNTIME_DIR
    save_figure(build_figure(load_runs(runtime_dir)), OUTPUT_PATH)
