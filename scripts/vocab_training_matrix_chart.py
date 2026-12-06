"""
Generate a coverage grid of the vocabulary training matrix from each run's run_config.json.

  Rows:     training size in documents (100,000 ... entire stratified corpus)
  Columns:  one per (algorithm, engine) pair, grouped under their algorithm
  Markers:  inside each cell, one marker per vocabulary size in subword units (35k, 50k, 75k);
            a filled marker is a run that was trained, a small hollow marker is a combination
            that was not

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_training_matrix_chart.py [/path/to/models/runtime]

Output (next to this script):
    scripts/vocab_training_matrix_chart.png
"""

import os
import sys

import plotly.graph_objects as go

from chart_lib.paths import MODELS_RUNTIME_DIR, SCRIPTS_DIR
from chart_lib.plotly_io import save_figure
from chart_lib.plotly_style import darkmint_at
from chart_lib.vocab_runs import (
    ALGORITHMS,
    FULL_CORPUS_DOCS,
    IMPLEMENTATIONS,
    SAMPLE_LABELS,
    VOCAB_SIZES,
    read_run_configs,
)

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "vocab_training_matrix_chart.png")

# (sample_doc_count, row label)
DOC_COLUMNS = [
    (sample, f"{sample:,}" if sample is not None else f"{FULL_CORPUS_DOCS:,}<br>(entire corpus)")
    for sample in SAMPLE_LABELS
]
VOCAB_OFFSETS = {35_000: -0.24, 50_000: 0.0, 75_000: 0.24}
VOCAB_COLORS = {35_000: darkmint_at(0.35), 50_000: darkmint_at(0.65), 75_000: darkmint_at(1.0)}

# left to right: ((engine, model_type), engine label)
COLUMNS = [
    ((engine, model_type), IMPLEMENTATIONS[engine][0])
    for model_type in ALGORITHMS
    for engine in IMPLEMENTATIONS
]
ALGORITHM_GROUPS = [("BPE", 0, 1), ("Unigram", 2, 3)]  # label, first column, last column
RIGHT_PAD = 1.0  # extra x range on the right, for the per-row run counts
LINE = "#555555"


def load_runs(runtime_dir: str) -> set[tuple]:
    """Return the set of (engine, model_type, sample_doc_count, vocab_size) that were trained."""
    return {
        (c["engine"], c["model_type"], c["sample_doc_count"], c["vocab_size_requested"])
        for c in read_run_configs(runtime_dir).values()
    }


def build_figure(runs: set[tuple]) -> go.Figure:
    n_rows, n_cols = len(DOC_COLUMNS), len(COLUMNS)
    fig = go.Figure()

    for vocab in VOCAB_SIZES:
        done_x, done_y, done_text, todo_x, todo_y = [], [], [], [], []
        for r, (docs, doc_label) in enumerate(DOC_COLUMNS):
            for c, ((engine, model_type), engine_label) in enumerate(COLUMNS):
                x, y = c + VOCAB_OFFSETS[vocab] * 1.1, n_rows - 1 - r
                if (engine, model_type, docs, vocab) in runs:
                    done_x.append(x)
                    done_y.append(y)
                    done_text.append(
                        f"{model_type.upper() if model_type == 'bpe' else 'Unigram'}, {engine_label}<br>"
                        f"{doc_label.replace('<br>', ' ')} documents, {vocab // 1000}k"
                    )
                else:
                    todo_x.append(x)
                    todo_y.append(y)
        fig.add_trace(
            go.Scatter(
                x=done_x,
                y=done_y,
                mode="markers",
                text=done_text,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=18, color=VOCAB_COLORS[vocab], line=dict(color="white", width=1)),
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=todo_x,
                y=todo_y,
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
                marker=dict(size=6, color="white", line=dict(color="#b0b0b0", width=1)),
            )
        )

    def annotate(**kwargs):
        kwargs.setdefault("showarrow", False)
        kwargs.setdefault("font", dict(size=13))
        fig.add_annotation(**kwargs)

    # Row labels are the axis ticks; per-row run counts at the right, total at the bottom right.
    for r, (docs, _) in enumerate(DOC_COLUMNS):
        count = sum(1 for run in runs if run[2] == docs)
        annotate(x=n_cols - 0.4, y=n_rows - 1 - r, text=f"<b>{count}</b> runs", xanchor="left")
    annotate(
        x=n_cols - 0.4,
        y=1.0,
        xref="x",
        yref="paper",
        text="<b>Runs</b>",
        xanchor="left",
        yanchor="bottom",
    )
    annotate(
        x=n_cols - 0.4,
        y=-0.03,
        xref="x",
        yref="paper",
        text=f"<b>{len(runs)}</b> in total",
        xanchor="left",
        yanchor="top",
    )

    # Column headers: engine and its run count, algorithm bracket above.
    for c, ((engine, model_type), engine_label) in enumerate(COLUMNS):
        count = sum(1 for run in runs if run[0] == engine and run[1] == model_type)
        annotate(
            x=c,
            y=1.0,
            xref="x",
            yref="paper",
            yanchor="bottom",
            text=f"{engine_label}<br><b>{count}</b> runs",
        )
    for label, first, last in ALGORITHM_GROUPS:
        annotate(
            x=(first + last) / 2,
            y=1.115,
            xref="x",
            yref="paper",
            yanchor="bottom",
            text=f"<b>{label}</b>",
            font=dict(size=14),
        )

    # Vocabulary size under every column; bracket and caption below.
    for c in range(n_cols):
        for vocab in VOCAB_SIZES:
            annotate(
                x=c + VOCAB_OFFSETS[vocab] * 1.1,
                y=-0.012,
                xref="x",
                yref="paper",
                yanchor="top",
                text=f"{vocab // 1000}k",
                font=dict(size=11, color="#555555"),
            )
    annotate(
        x=(n_cols - 1) / 2,
        y=-0.105,
        xref="x",
        yref="paper",
        yanchor="top",
        text="<b>Vocabulary Size</b><br>(subword units; one marker per size in each cell)",
    )

    # Header over the row labels, level with the "Runs" header on the other side.
    annotate(
        x=-0.02,
        y=1.0,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="bottom",
        align="right",
        text="<b>Training Size</b><br>(documents)",
    )

    # Boxed key, centred under the vocabulary-size caption.
    annotate(
        x=(n_cols - 1) / 2,
        y=-0.185,
        xref="x",
        yref="paper",
        xanchor="center",
        yanchor="top",
        text=(
            f'<span style="color:{VOCAB_COLORS[50_000]};font-size:18px">\u25cf</span>&nbsp; Trained'
            "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
            '<span style="color:#9a9a9a;font-size:18px">\u25cb</span>&nbsp; Not trained'
        ),
        bgcolor="white",
        bordercolor=LINE,
        borderwidth=1,
        borderpad=8,
    )

    shapes = (
        [
            dict(
                type="line",
                x0=c - 0.5,
                x1=c - 0.5,
                y0=-0.5,
                y1=n_rows - 0.5,
                line=dict(color="#e0e0e0", width=1),
            )
            for c in range(n_cols + 1)
        ]
        + [
            dict(
                type="line",
                x0=-0.5,
                x1=n_cols - 0.5,
                y0=r - 0.5,
                y1=r - 0.5,
                line=dict(color="#e0e0e0", width=1),
            )
            for r in range(n_rows + 1)
        ]
        + [
            dict(
                type="line",
                xref="x",
                yref="paper",
                x0=first - 0.45,
                x1=last + 0.45,
                y0=1.11,
                y1=1.11,
                line=dict(color=LINE, width=1),
            )
            for _, first, last in ALGORITHM_GROUPS
        ]
        + [
            dict(
                type="line",
                xref="x",
                yref="paper",
                x0=-0.45,
                x1=n_cols - 0.55,
                y0=-0.095,
                y1=-0.095,
                line=dict(color=LINE, width=1),
            ),
            dict(
                type="line",
                xref="x",
                yref="paper",
                x0=n_cols - 0.4,
                x1=n_cols + 0.4,
                y0=0,
                y1=0,
                line=dict(color=LINE, width=1),
            ),
        ]
    )

    # A heavier line between the BPE and Unigram column groups, matching the header brackets.
    shapes.append(
        dict(
            type="line",
            x0=1.5,
            x1=1.5,
            y0=-0.5,
            y1=n_rows - 0.5,
            line=dict(color="#9a9a9a", width=1.5),
        )
    )

    fig.update_layout(
        title=dict(
            text="Vocabulary Training Matrix",
            font=dict(size=17),
            xref="paper",
            x=((n_cols) / 2) / (n_cols + RIGHT_PAD),
            xanchor="center",
            y=0.975,
            yanchor="top",
            yref="container",
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=920,
        height=1060,
        margin=dict(t=190, b=200, l=185, r=40),
        font=dict(size=13),
        shapes=shapes,
    )
    fig.update_xaxes(
        range=[-0.5, n_cols - 0.5 + RIGHT_PAD],
        tickvals=[],
        showgrid=False,
        zeroline=False,
    )
    fig.update_yaxes(
        range=[-0.5, n_rows - 0.5],
        tickvals=list(range(n_rows)),
        ticktext=[label for _, label in reversed(DOC_COLUMNS)],
        showgrid=False,
        zeroline=False,
        tickfont=dict(size=14),
        ticklabelstandoff=14,
    )
    return fig


if __name__ == "__main__":
    runtime_dir = sys.argv[1] if len(sys.argv) > 1 else MODELS_RUNTIME_DIR
    save_figure(build_figure(load_runs(runtime_dir)), OUTPUT_PATH)
