"""
Generate a two-panel chart comparing each domain's share of the normalized corpus with its
share of the targeted vocabulary-training sample, from corpus_target_doc_counts.csv (written
by bert_vocabulary_corpus.ipynb, Section 6).

  Left panel:  The 10 largest domains by document count - share of the normalized corpus vs.
               share of the targeted sample (%), every bar labelled
  Right panel: Every domain with at least MIN_DOCS documents - corpus share vs. sample share
               on log-log axes; a domain on the diagonal is sampled exactly in proportion

Usage (run from the repository root):
    uv run --project scripts python scripts/vocab_domain_share_chart.py [/path/to/corpus_target_doc_counts.csv]

Output (next to this script):
    scripts/vocab_domain_share_chart.png
"""

import csv
import math
import os
import sys
from collections import defaultdict

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import SCRIPTS_DIR, TARGET_DOC_COUNTS_CSV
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

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "vocab_domain_share_chart.png")
TOP_DOMAINS = 10
MIN_DOCS = 1_000  # scatter only domains with enough documents for a stable share
HIGHLIGHT = "blogspot.com"

DECADE_TICKS = [0.001, 0.01, 0.1, 1, 10]  # log-axis ticks: decades only, no 2/5 clutter

MARGIN = dict(t=105, b=125, l=70, r=20)
PLOT_WIDTH = 900
PLOT_HEIGHT = 400
CANVAS_WIDTH = MARGIN["l"] + PLOT_WIDTH + MARGIN["r"]
CANVAS_HEIGHT = MARGIN["t"] + PLOT_HEIGHT + MARGIN["b"]

CORPUS_COLOR = darkmint_at(0.35)
SAMPLE_COLOR = darkmint_at(1.0)


# ---------------------------------------------------------------------------
# Load CSV
# ---------------------------------------------------------------------------


def load_domain_counts(path: str) -> tuple[dict, dict]:
    """Return (docs_by_domain, target_by_domain), summed over sources."""
    docs: dict[str, int] = defaultdict(int)
    target: dict[str, int] = defaultdict(int)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            docs[row["domain"]] += int(row["doc_count"])
            target[row["domain"]] += int(row["target_doc_count"])
    return docs, target


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(path: str) -> go.Figure:
    docs, target = load_domain_counts(path)
    total_docs, total_target = sum(docs.values()), sum(target.values())

    def corpus_share(d: str) -> float:
        return float(100 * docs[d] / total_docs)

    def sample_share(d: str) -> float:
        return float(100 * target[d] / total_target)

    top = sorted(docs, key=lambda d: docs[d], reverse=True)[:TOP_DOMAINS]
    scattered = [d for d in docs if docs[d] >= MIN_DOCS and target[d] > 0]
    others = [d for d in scattered if d != HIGHLIGHT]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.5, 0.5],
        subplot_titles=[
            f"Top {TOP_DOMAINS} Domains:<br>Share of Corpus vs. Share of Sample",
            f"All Domains With at Least {MIN_DOCS:,} Documents<br>({len(scattered):,} domains)",
        ],
        horizontal_spacing=0.1,
    )

    for name, color, share in (
        ("Normalized corpus", CORPUS_COLOR, corpus_share),
        ("Targeted sample", SAMPLE_COLOR, sample_share),
    ):
        fig.add_trace(
            go.Bar(
                x=top,
                y=[share(d) for d in top],
                name=name,
                marker=dict(color=color),
                text=[f"{share(d):.2f}" for d in top],
                textposition="outside",
                # two labels per group do not fit side by side, so stand them upright
                textangle=-90,
                textfont=dict(size=FONT_SIZE_LABEL),
                cliponaxis=False,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[corpus_share(d) for d in others],
            y=[sample_share(d) for d in others],
            mode="markers",
            marker=dict(size=4, color=darkmint_at(0.6), opacity=0.35),
            text=others,
            hovertemplate="%{text}<br>corpus %{x:.4f}%, sample %{y:.4f}%<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[corpus_share(HIGHLIGHT)],
            y=[sample_share(HIGHLIGHT)],
            mode="markers",
            marker=dict(size=10, color=SAMPLE_COLOR, line=dict(color="white", width=1)),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    low = min(min(corpus_share(d), sample_share(d)) for d in scattered) * 0.7
    high = max(corpus_share(top[0]), sample_share(top[0])) * 3  # headroom above the largest domain
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            line=dict(color="#333333", dash="dash", width=1.5),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    fig.add_annotation(
        x=math.log10(corpus_share(HIGHLIGHT)),
        y=math.log10(sample_share(HIGHLIGHT)),
        xref="x2",
        yref="y2",
        text=(
            f"<b>{HIGHLIGHT}</b><br>"
            f"{corpus_share(HIGHLIGHT):.2f}% of corpus<br>"
            f"{sample_share(HIGHLIGHT):.2f}% of sample"
        ),
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=1,
        arrowcolor=SAMPLE_COLOR,
        standoff=6,
        ax=-25,
        ay=260,
        align="left",
        bgcolor="white",
        bordercolor=SAMPLE_COLOR,
        borderwidth=1,
        borderpad=6,
        font=dict(size=FONT_SIZE_LABEL, color="#1a1a1a"),
    )
    fig.add_annotation(
        x=0.03,
        y=0.97,
        xref="x2 domain",
        yref="y2 domain",
        xanchor="left",
        yanchor="top",
        text=(
            "<b>- - -  Dashed line: equal share</b><br>"
            "A domain on the line has the same share<br>"
            "of the sample as of the corpus."
        ),
        showarrow=False,
        align="left",
        bgcolor="white",
        bordercolor="#333333",
        borderwidth=1,
        borderpad=6,
        font=dict(size=FONT_SIZE_LABEL, color="#1a1a1a"),
    )

    fig.update_layout(
        **base_layout(
            "Domain Shares: Normalized Corpus vs. Targeted Vocabulary-Training Sample<br>"
            f"<span style='font-size:{FONT_SIZE_LABEL}px'>{total_docs:,} documents in the corpus, "
            f"{total_target:,} targeted &nbsp;|&nbsp; {len(docs):,} domains</span>",
            CANVAS_WIDTH,
            CANVAS_HEIGHT,
            MARGIN,
            barmode="group",
            legend=dict(
                orientation="h",
                x=0.25,
                y=-110 / PLOT_HEIGHT,
                xanchor="center",
                yanchor="top",
                font=dict(size=FONT_SIZE_LABEL),
            ),
        )
    )
    # never auto-shrink value labels
    fig.update_layout(uniformtext=dict(minsize=FONT_SIZE_LABEL, mode="show"))
    # panel titles
    style_panel_titles(fig, dict(yref="paper", y=1))

    fig.update_xaxes(tickangle=-35, tickfont=dict(size=FONT_SIZE_LABEL), **PLAIN_AXIS, row=1, col=1)
    fig.update_yaxes(
        title=dict(text="Share of Documents (%)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        range=[0, max(corpus_share(top[0]), sample_share(top[0])) * 1.15],
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        type="log",
        tickvals=DECADE_TICKS,
        ticktext=[f"{t:g}" for t in DECADE_TICKS],
        minor=dict(showgrid=False),
        title=dict(text="Share of Normalized Corpus (%)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        range=[math.log10(low), math.log10(high)],
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=2,
    )
    fig.update_yaxes(
        type="log",
        tickvals=DECADE_TICKS,
        ticktext=[f"{t:g}" for t in DECADE_TICKS],
        minor=dict(showgrid=False),
        title=dict(text="Share of Targeted Sample (%)", font=dict(size=FONT_SIZE_AXIS_TITLE)),
        range=[math.log10(low), math.log10(high)],
        tickfont=dict(size=FONT_SIZE_LABEL),
        **GRID_AXIS,
        row=1,
        col=2,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else TARGET_DOC_COUNTS_CSV
    save_figure(build_figure(csv_path), OUTPUT_PATH)
