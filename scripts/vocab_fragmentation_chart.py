"""
Generate a three-panel fragmentation chart of the trained vocabularies from
evaluation.json (written by models/run_tokenizer_matrix.sh).

One panel per vocabulary size (35k / 50k / 75k). In every panel the x-axis is the
number of stratified documents the vocabulary was trained on and the y-axis is the
held-out tokens-per-word (lower = less fragmentation). One line per (engine, model
type): SentencePiece / HF tokenizers x BPE / Unigram. Unigram was only trained up to
250k documents, SentencePiece BPE up to 2M, and only HF tokenizers BPE on the full
stratified corpus ("Full").

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_fragmentation_chart.py [/path/to/evaluation.json]

Output (next to this script):
    scripts/vocab_fragmentation_chart.png
"""

import os
import sys

import plotly.graph_objects as go

from chart_lib.paths import MODELS_RUNTIME_DIR, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    GRID_AXIS,
    PLAIN_AXIS,
    base_layout,
    style_panel_titles,
)
from chart_lib.vocab_runs import (
    SAMPLE_LABELS,
    SERIES,
    VOCAB_SIZES,
    load_evaluation,
    parse_run_name,
    vocab_size_panels,
)

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "vocab_fragmentation_chart.png")

SAMPLE_ORDER = [
    "full" if sample is None else str(sample) for sample in SAMPLE_LABELS
]  # as in the run names
SAMPLE_NAMES = list(SAMPLE_LABELS.values())
X_RANGE = [-0.4, 9.9]  # extra room on the right of the last category, for the line labels

MARGIN = dict(t=100, b=75, l=75, r=15)
PLOT_WIDTH = 920
PLOT_HEIGHT = 340
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]


# ---------------------------------------------------------------------------
# Load evaluation.json
# ---------------------------------------------------------------------------


def load_fragmentation(path: str) -> dict[tuple[str, str, int, str], float]:
    """Return {(engine, model_type, vocab_size, sample): overall tokens_per_word}."""
    return {
        parse_run_name(name): overall["tokens_per_word"]
        for name, overall in load_evaluation(path).items()
    }


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(runs: dict) -> go.Figure:
    fig = vocab_size_panels()

    for col, vocab_size in enumerate(VOCAB_SIZES, start=1):
        axis_suffix = "" if col == 1 else str(col)  # Plotly's axis id for this panel: x, x2, x3
        for (engine, model_type), (label, color, symbol, dash) in SERIES.items():
            points = [
                (SAMPLE_NAMES[i], runs[(engine, model_type, vocab_size, sample)])
                for i, sample in enumerate(SAMPLE_ORDER)
                if (engine, model_type, vocab_size, sample) in runs
            ]
            fig.add_trace(
                go.Scatter(
                    x=[p[0] for p in points],
                    y=[p[1] for p in points],
                    mode="lines+markers",
                    name=label,
                    showlegend=False,
                    line=dict(color=color, dash=dash, width=2.5),
                    marker=dict(
                        size=9, color=color, symbol=symbol, line=dict(color="white", width=1)
                    ),
                    hovertemplate=f"{label}<br>%{{x}} docs: %{{y:.4f}} tokens/word<extra></extra>",
                ),
                row=1,
                col=col,
            )
            # Name each line at its right end instead of using a legend.
            x_end, y_end = points[-1]
            fig.add_annotation(
                x=x_end,
                y=y_end,
                xref=f"x{axis_suffix}",
                yref=f"y{axis_suffix}",
                showarrow=False,
                # two lines: the name, then the algorithm
                text=f"<b>{'<br>'.join(label.rsplit(' ', 1))}</b>",
                xanchor="left",
                xshift=8,
                align="left",
                font=dict(size=FONT_SIZE_LABEL, color=color),
            )

    all_values = list(runs.values())
    fig.update_layout(
        **base_layout(
            "Held-Out Fragmentation of Trained Vocabularies — Subword Tokens per Unit<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>{len(runs)} runs &nbsp;|&nbsp; lower is better "
            "&nbsp;|&nbsp; held-out text: Hellenic Parliament (Laws and Plenary Sessions)</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
        )
    )
    # the panel titles
    style_panel_titles(fig, dict(yref="paper"))
    fig.update_xaxes(
        title=dict(text="Training Documents", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        categoryorder="array",
        categoryarray=SAMPLE_NAMES,
        range=X_RANGE,
        tickangle=-45,
        tickfont=dict(size=FONT_SIZE_LABEL),
        **PLAIN_AXIS,
    )
    fig.update_yaxes(**GRID_AXIS, tickfont=dict(size=FONT_SIZE_LABEL))
    fig.update_yaxes(
        title=dict(text="Subword Tokens per Unit (held-out)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        range=[min(all_values) - 0.05, max(all_values) + 0.05],
        row=1,
        col=1,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    json_path = (
        sys.argv[1] if len(sys.argv) > 1 else os.path.join(MODELS_RUNTIME_DIR, "evaluation.json")
    )
    save_figure(build_figure(load_fragmentation(json_path)), OUTPUT_PATH)
