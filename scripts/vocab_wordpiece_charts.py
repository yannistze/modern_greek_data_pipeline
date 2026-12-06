"""
Generate the two three-panel bar charts of the exported WordPiece vocabularies under the BERT tokenizer, from
vocab_wordpiece_evaluation.json (written by `vocab_selection_analysis.py fragmentation`):

  * the runs trained on 250,000 documents, all four implementation / algorithm combinations (the largest sample size
    shared by all four) -> vocab_wordpiece_250k_chart.png
  * the BPE runs trained on 2,000,000 documents of both implementations (the largest sample size shared by both BPE
    implementations) -> vocab_wordpiece_bpe_2m_chart.png

  Left panel:   tokens per unit (lower = less fragmentation)
  Middle panel: share of units represented by a single token (higher = more units kept whole)
  Right panel:  [UNK] share of tokens (log scale)

Bars are grouped by implementation and algorithm, with one bar per vocabulary size. All values are on the 455-document
held-out sample. Both charts share one layout, label formats and colours; the value axes are fitted to each chart's own
data, so the bars are read against fine gridlines instead of value labels.

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_wordpiece_charts.py [evaluation.json]

Output (next to this script):
    scripts/vocab_wordpiece_250k_chart.png
    scripts/vocab_wordpiece_bpe_2m_chart.png
"""

import math
import os
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import SCRIPTS_DIR, VOCAB_SELECTION_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import (
    FONT_SIZE_AXIS_TITLE,
    FONT_SIZE_LABEL,
    GRID_AXIS,
    PLAIN_AXIS,
    base_layout,
    darkmint_at,
    style_panel_titles,
)
from chart_lib.vocab_runs import VOCAB_SIZES, load_evaluation, parse_run_name

EVALUATION_PATH = os.path.join(VOCAB_SELECTION_DIR, "vocab_wordpiece_evaluation.json")

MARGIN = dict(t=105, b=165, l=75, r=15)
PLOT_WIDTH = 920
PLOT_HEIGHT = 380
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]
# distance from the bottom of the plot to the top of the legend (below the slanted labels)
KEY_TOP_PX = 120

# (implementation, algorithm) -> two-line axis label (implementation, then algorithm), drawn at 45 degrees
GROUPS = {
    ("hf_tokenizers", "bpe"): "HF tokenizers<br>BPE",
    ("sentencepiece", "bpe"): "SentencePiece<br>BPE",
    ("sentencepiece", "unigram"): "SentencePiece<br>Unigram",
    ("hf_tokenizers", "unigram"): "HF tokenizers<br>Unigram",
}
# (output file, training documents, (implementation, algorithm) groups, title)
CHARTS = [
    (
        "vocab_wordpiece_250k_chart.png",
        "250000",
        list(GROUPS),
        "Exported Vocabularies Under the BERT Tokenizer (250,000 Training Documents)",
    ),
    (
        "vocab_wordpiece_bpe_2m_chart.png",
        "2000000",
        [("hf_tokenizers", "bpe"), ("sentencepiece", "bpe")],
        "BPE Vocabularies Under the BERT Tokenizer (2,000,000 Training Documents)",
    ),
]


# (panel title, key in the result, y-axis title)
PANELS = [
    (
        "Subword Tokens per Unit<br>(Fragmentation)",
        "tokens_per_word",
        "Subword Tokens per Unit (held-out)",
    ),
    ("Complete-Unit Representation", "whole_unit_share", None),
    ("[UNK] Token Share<br>(log scale)", "unk_rate", None),
]

# Fine gridlines instead of value labels: the reader reads each bar against a scale that resolves the differences.
MINOR_GRID = dict(showgrid=True, gridcolor="#f0f0f0", gridwidth=1)
# shares spanning more than this factor get ticks at 1, 2 and 5 of each decade, else at 1 to 9
LOG_SPAN = 30


def percent(fraction: float) -> str:
    return f"{100 * fraction:.4g}%"


def fragmentation_axis(values: list[float]) -> dict:
    """Tokens per unit from 1.0 (one token per unit) to just above the largest value, ticks every 0.02."""
    top = round(math.ceil((max(values) + 0.005) / 0.02) * 0.02, 2)
    return dict(
        range=[1.0, top], dtick=0.02, tickformat=".2f", minor=dict(dtick=0.01, **MINOR_GRID)
    )


def unk_axis(values: list[float]) -> dict:
    """The log axis of the [UNK] share, from just below the smallest value to just above the largest. Ticks at 1, 2
    and 5 of each decade when the shares span orders of magnitude, at 1 to 9 when they are close together."""
    low, high = min(values), max(values)
    wide = high / low > LOG_SPAN
    multipliers = (1, 2, 5) if wide else tuple(range(1, 10))
    candidates = [m * 10.0**e for e in range(-9, 1) for m in multipliers]
    first = max(t for t in candidates if t <= low * 1.0001)
    last = min(t for t in candidates if t >= high * 0.9999)
    ticks = [t for t in candidates if first * 0.9999 <= t <= last * 1.0001]
    return dict(
        type="log",
        range=[math.log10(first * 0.8), math.log10(last * 1.5 if wide else high * 1.15)],
        tickvals=ticks,
        ticktext=[percent(t) for t in ticks],
        minor=dict(dtick="D1", **MINOR_GRID),
    )


def load_runs(
    path: str, sample: str, groups: list[tuple[str, str]]
) -> dict[tuple[str, str, int], dict]:
    """The overall results of the runs trained on `sample` documents, keyed by (implementation, algorithm, size)."""
    runs = {}
    for name, overall in load_evaluation(path).items():
        engine, model_type, vocab_size, run_sample = parse_run_name(name)
        if run_sample == sample and (engine, model_type) in groups:
            # The rate in the file is rounded to six decimals; the counts give the exact share.
            runs[(engine, model_type, vocab_size)] = {
                **overall,
                "unk_rate": overall["num_unk"] / overall["num_tokens"],
            }
    return runs


def build_figure(runs: dict, groups: list[tuple[str, str]], title: str) -> go.Figure:
    def values(key: str) -> list[float]:
        return [
            runs[(engine, model_type, size)][key]
            for engine, model_type in groups
            for size in VOCAB_SIZES
        ]

    unk_settings = unk_axis(values("unk_rate"))
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[panel[0] for panel in PANELS],
        horizontal_spacing=0.08,
    )
    labels = [GROUPS[group] for group in groups]
    for i, vocab_size in enumerate(VOCAB_SIZES):
        color = darkmint_at(0.3 + 0.35 * i)
        cells = [runs[(engine, model_type, vocab_size)] for engine, model_type in groups]
        for col, (_, key, _) in enumerate(PANELS, start=1):
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=[c[key] for c in cells],
                    name=f"{vocab_size // 1000}k",
                    legendgroup=f"{vocab_size}",
                    showlegend=(col == 1),
                    marker=dict(color=color),
                ),
                row=1,
                col=col,
            )

    fig.update_layout(
        **base_layout(
            title,
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            barmode="group",
            legend=dict(
                title=dict(
                    text="&nbsp;Vocabulary Size&nbsp;&nbsp;", font=dict(size=FONT_SIZE_LABEL)
                ),
                orientation="h",
                x=0.5,
                y=-KEY_TOP_PX / PLOT_HEIGHT,
                xanchor="center",
                yanchor="top",
                bordercolor="#555555",
                borderwidth=1,
                bgcolor="white",
                font=dict(size=FONT_SIZE_LABEL),
            ),
        )
    )
    style_panel_titles(fig, dict(yref="paper", y=1))
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=FONT_SIZE_LABEL), **PLAIN_AXIS)
    # Value axes fitted to this chart's data.
    fig.update_yaxes(
        title=dict(text=PANELS[0][2], font=dict(size=FONT_SIZE_AXIS_TITLE)),
        **fragmentation_axis(values("tokens_per_word")),
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        range=[0, 1.0],
        tickvals=[i / 10 for i in range(11)],
        tickformat=".0%",
        minor=dict(dtick=0.05, **MINOR_GRID),
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        **unk_settings,
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=3,
    )
    return fig


if __name__ == "__main__":
    evaluation = sys.argv[1] if len(sys.argv) > 1 else EVALUATION_PATH
    for file_name, sample, groups, title in CHARTS:
        save_figure(
            build_figure(load_runs(evaluation, sample, groups), groups, title),
            os.path.join(SCRIPTS_DIR, file_name),
        )
