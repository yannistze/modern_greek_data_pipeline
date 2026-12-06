"""
Plot the mean and median stop-word ratio of every Community-OSCAR snapshot
before vs. after text-unit filtering (and document exclusion).

The values are read from the section_c/stop_word_ratio.html plots that the
processing pipeline already writes for each snapshot: the figure annotations
carry "mean: X  median: Y" for the before-filtering panel followed by the
after-filtering panel.

  Top panel:    Mean stop-word ratio
  Bottom panel: Median stop-word ratio

Annual snapshots (2014-2019) and quarterly snapshots (2020 Q1-2024 Q3) are
separated on both panels. 2023 Q3 has no snapshot and is left as an empty slot
(marked with * on the axis; explain it in the figure note, the plot has no footnote).

Usage (run from the repository root):
    uv run --project scripts python scripts/oscar_stopword_ratio_chart.py [/path/to/storage/data]

Output (next to this script):
    scripts/oscar_stopword_ratio_chart.png
"""

import glob
import html
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from chart_lib.paths import DATA_ROOT, SCRIPTS_DIR
from chart_lib.plotly_io import load_embedded_figure
from chart_lib.sources import OSCAR_SOURCE_PREFIX

OUTPUT_PATH = os.path.join(SCRIPTS_DIR, "oscar_stopword_ratio_chart.png")

NAVY = "#143F5B"
TEAL = "#3A7D8C"
GREY = "#8a8a8a"

ANNUAL = [str(year) for year in range(2014, 2020)]
QUARTERLY = [
    f"{year} Q{quarter}"
    for year in range(2020, 2025)
    for quarter in range(1, 5)
    if not (year == 2024 and quarter == 4)
]
NO_SNAPSHOT = "2023 Q3"

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def snapshot_source(label: str) -> str:
    """Source name of a snapshot label, e.g. '2021 Q3' -> 'el_community_oscar_2021_q3'."""
    return OSCAR_SOURCE_PREFIX + label.lower().replace(" ", "_")


def plot_annotation_texts(html_path: str) -> list[str]:
    """Plain-text annotations of the figure embedded in a plotly HTML file."""
    _, layout = load_embedded_figure(html_path)
    return [
        re.sub(r"<[^>]+>", " ", html.unescape(annotation.get("text", "")))
        for annotation in layout.get("annotations", [])
    ]


def parse_number(text: str, name: str) -> float:
    match = re.search(rf"{name}:\s*(\S+)", text)
    return float(match.group(1)) if match and match.group(1) != "nan" else float("nan")


def load_snapshot(data_dir: str, label: str) -> dict[str, tuple[float, float]]:
    """{'mean': (before, after), 'median': (before, after)} for one snapshot."""
    pattern = os.path.join(
        data_dir,
        snapshot_source(label),
        "materialized",
        "*",
        "plots",
        "section_c",
        "stop_word_ratio.html",
    )
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No stop_word_ratio.html for {label}: {pattern}")
    stats = [text for text in plot_annotation_texts(paths[-1]) if "mean:" in text]
    before, after = stats[:2]
    return {
        "mean": (parse_number(before, "mean"), parse_number(after, "mean")),
        "median": (parse_number(before, "median"), parse_number(after, "median")),
    }


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


def build_figure(data: dict[str, dict]) -> Figure:
    labels = ANNUAL + [None] + QUARTERLY  # None = annual/quarterly divider
    gap = labels.index(None)
    missing = labels.index(NO_SNAPSHOT)
    labelled = {
        i: label for i, label in enumerate(labels) if label
    }  # position -> label, without the divider
    runs = [
        list(range(0, gap)),
        list(range(gap + 1, missing)),
        list(range(missing + 1, len(labels))),
    ]

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bbbbbb"}
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 8.2),
        sharex=True,
        gridspec_kw=dict(hspace=0.34, left=0.08, right=0.98, top=0.80, bottom=0.14),
    )

    for ax, (stat, title) in zip(axes, [("mean", "Mean"), ("median", "Median")], strict=False):
        for run in runs:
            before = [data[labelled[i]][stat][0] for i in run]
            after = [data[labelled[i]][stat][1] for i in run]
            ax.fill_between(
                run,
                before,
                after,
                where=[b == b for b in before],
                color=TEAL,
                alpha=0.15,
                lw=0,
                zorder=1,
            )
            ax.plot(
                run,
                before,
                color=NAVY,
                lw=1.6,
                ls=(0, (4, 2)),
                marker="o",
                mfc="white",
                mew=1.6,
                ms=6,
                zorder=3,
            )
            ax.plot(run, after, color=TEAL, lw=2.2, marker="o", ms=6, zorder=4)

        ax.axvline(gap, color="#bbbbbb", lw=1, ls=":")
        ax.set_ylim(0.25, 0.40)
        ax.set_ylabel("Stop-Word Ratio")
        ax.grid(axis="y", color="#ececec")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="center", fontsize=12.5, fontweight="bold", pad=18)
        xform = ax.get_xaxis_transform()
        ax.text(
            (gap - 1) / 2,
            1.015,
            "Annual",
            transform=xform,
            color=GREY,
            ha="center",
            va="bottom",
            fontsize=10,
        )
        ax.text(
            (gap + 1 + len(labels) - 1) / 2,
            1.015,
            "Quarterly",
            transform=xform,
            color=GREY,
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ticks = list(labelled)
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels(
        [labelled[i] + ("*" if i == missing else "") for i in ticks],
        rotation=45,
        ha="right",
        fontsize=10,
    )
    axes[-1].set_xlim(-0.6, len(labels) - 0.4)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls=(0, (4, 2)),
                color=NAVY,
                mfc="white",
                mew=1.6,
                lw=1.6,
                label="Before filtering",
            ),
            Line2D(
                [], [], marker="o", color=TEAL, lw=2.2, label="After filtering + document exclusion"
            ),
            Patch(color=TEAL, alpha=0.25, label="Shift from filtering"),
        ],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.53, 0.925),
        fontsize=11,
    )
    fig.suptitle(
        "Community-OSCAR Snapshots: Stop-Word Ratio Before vs. After Filtering",
        fontsize=15,
        fontweight="bold",
        x=0.53,
        ha="center",
        y=0.975,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_ROOT
    data = {
        label: load_snapshot(data_dir, label)
        for label in ANNUAL + QUARTERLY
        if label != NO_SNAPSHOT
    }
    print(f"Loaded {len(data)} Community-OSCAR snapshots from {data_dir}")

    build_figure(data).savefig(OUTPUT_PATH, dpi=130)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
