"""
Generate the removal-reason composition charts for all 41 corpus sources.

For every source, the share of removed text units attributed to each of the four
text-unit quality rules (applied sequentially, each unit counted under the first
rule that removed it):

    1. zero Modern Greek characters
    2. Modern Greek character ratio < 30%
    3. case-folded exact duplicate (within a document)
    4. concatenated words (pure Modern Greek token > 25 characters)

Data are read from the published `dataset_filter_text_unit_totals.html` plots
(section_a), i.e. the same aggregate counts shown in the EDA, so no raw documents
are re-processed. For each source the latest run directory is used. Kept/dropped
counts and the per-rule drop counts embedded in each plot are cross-checked
(sum of rule counts must equal the dropped total).

Colors: one distinct hue per rule (deep blue, amber, blue, rose), the same family as the Wikimedia
domain chart, so neighbouring segments differ in hue and lightness and stay apart in print.

Two standalone charts are produced; both carry the same legend, rule-order note,
removed-% column, axis styling and fonts, so they can be used in different places:

  oscar_snapshots: Community-OSCAR snapshots, 100%-stacked columns in time order
  other_sources:   all other sources, 100%-stacked bars grouped by source family
                   (sorted by duplicate share within each group), preceded by one
                   pooled Community-OSCAR row (unit counts of all snapshots summed)

Usage (run from the repository root):
    uv run --project scripts python scripts/removal_reasons_charts.py [/path/to/data_root] [/path/to/output_dir]

Defaults:
    data_root  = /Volumes/mdrnGrDpData/storage/data
    output_dir = next to this script (scripts/)

Output:
    removal_reasons_oscar_snapshots.png
    removal_reasons_other_sources.png
"""

import glob
import os
import sys
from collections.abc import Callable
from typing import Any, NamedTuple

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_lib.paths import DATA_ROOT, SCRIPTS_DIR
from chart_lib.plotly_io import load_embedded_figure, save_figure
from chart_lib.plotly_style import readable_text_color

DEFAULT_OUT_DIR = SCRIPTS_DIR
OUTPUT_FILENAMES = {
    "oscar": "removal_reasons_oscar_snapshots.png",
    "other": "removal_reasons_other_sources.png",
}

# ---------------------------------------------------------------------------
# Rules and palette: one distinct hue per rule
# ---------------------------------------------------------------------------

RULES = ["zero", "low", "dup", "concat"]  # rule-application order
RULE_COLORS = {
    "zero": "#0b4f6c",  # deep blue
    "low": "#f5a623",  # amber
    "dup": "#2b8cbe",  # blue (the dominant segment, so the calmest hue)
    "concat": "#d1495b",  # rose (a thin sliver in most rows, so the strongest accent)
}
RULE_NAMES = {
    "zero": "Zero Modern Greek characters",
    "low": "Low Modern Greek ratio (&lt;30%)",
    "dup": "Exact duplicate",
    "concat": "Concatenated words (&gt;25 chars)",
}
# Prefixes of the rule labels as written in the source plots
RULE_BY_LABEL_PREFIX = {
    "Zero Modern Greek chars": "zero",
    "Low Modern Greek ratio": "low",
    "Exact duplicate": "dup",
    "Concatenated words": "concat",
}

# Chart chrome: recessive hairlines, light-gray baseline, text in ink tones
SURFACE = "white"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
FONT = "Arial, Helvetica, sans-serif"

# ---------------------------------------------------------------------------
# Source groups (other-sources chart)
# ---------------------------------------------------------------------------

POOLED_OSCAR = "oscar_pooled"  # synthetic row: all Community-OSCAR snapshots summed

SOURCE_GROUPS = [
    ("Web Crawl", [(POOLED_OSCAR, "Community-OSCAR (pooled)")]),
    ("Translation Memory", [("el_opus", "OPUS")]),
    (
        "European Parliament",
        [
            ("el_europarl_adopted_texts", "Adopted Texts"),
            ("el_europarl_committee_documents", "Committee Documents"),
            ("el_europarl_documents", "Documents"),
            ("el_europarl_plenary_documents", "Plenary Documents"),
        ],
    ),
    (
        "Hellenic Parliament",
        [
            ("hellenic_parliament_laws", "Laws"),
            ("hellenic_parliament_plenary_sessions", "Plenary Sessions"),
        ],
    ),
    (
        "Greek Government Gazette",
        [
            ("gov_et_laws", "Laws"),
            ("gov_et_decrees", "Decrees"),
        ],
    ),
    (
        "Wikimedia",
        [
            ("el_wikipedia", "Wikipedia"),
            ("el_wikibooks", "Wikibooks"),
            ("el_wikinews", "Wikinews"),
            ("el_wikiquote", "Wikiquote"),
            ("el_wikisource", "Wikisource"),
            ("el_wikiversity", "Wikiversity"),
            ("el_wikivoyage", "Wikivoyage"),
        ],
    ),
    ("Archive", [("el_ert_archive", "ERT Digital Archive")]),
]


# ---------------------------------------------------------------------------
# Load data from the published Plotly HTML
# ---------------------------------------------------------------------------


def load_source(data_root: str, source: str) -> dict:
    pattern = os.path.join(
        data_root,
        source,
        "materialized",
        "*",
        "plots",
        "section_a",
        "dataset_filter_text_unit_totals.html",
    )
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No filter-totals plot for {source}: {pattern}")
    traces, _ = load_embedded_figure(matches[-1])

    kept_dropped = dict(zip(traces[0]["x"], traces[0]["y"], strict=False))
    kept, dropped = int(kept_dropped["Kept"]), int(kept_dropped["Dropped"])
    counts = {}
    for label, n in zip(traces[1]["x"], traces[1]["y"], strict=False):
        label = label.replace("<br>", " ")
        for prefix, rule in RULE_BY_LABEL_PREFIX.items():
            if label.startswith(prefix):
                counts[rule] = int(n)
    if set(counts) != set(RULES):
        raise ValueError(f"{source}: unexpected removal-reason labels {traces[1]['x']}")
    if sum(counts.values()) != dropped:
        raise ValueError(f"{source}: rule counts {counts} do not sum to dropped={dropped}")

    total = kept + dropped
    return {
        "source": source,
        "total": total,
        "dropped": dropped,
        "counts": counts,
        "removed_pct": 100 * dropped / total,
        # share of removed units per rule (None when nothing was removed)
        "share": None if dropped == 0 else {rule: counts[rule] / dropped for rule in RULES},
        "path": matches[-1],
    }


def pool_sources(rows: list[dict], source: str) -> dict:
    """Aggregate several sources by summing unit counts (large snapshots weigh more)."""
    total = sum(r["total"] for r in rows)
    dropped = sum(r["dropped"] for r in rows)
    counts = {rule: sum(r["counts"][rule] for r in rows) for rule in RULES}
    assert sum(counts.values()) == dropped
    return {
        "source": source,
        "total": total,
        "dropped": dropped,
        "counts": counts,
        "removed_pct": 100 * dropped / total,
        "share": {rule: counts[rule] / dropped for rule in RULES},
        "path": None,
    }


def oscar_sources(data_root: str) -> list[str]:
    """Community-OSCAR snapshot source names in time order (annual before quarterly within a year)."""
    names = [
        os.path.basename(path)
        for path in glob.glob(os.path.join(data_root, "el_community_oscar_*"))
        if os.path.isdir(path)
    ]

    def time_order(source: str) -> tuple[int, str]:
        parts = source.split("_")  # el community oscar 2020 q1
        return int(parts[3]), parts[4] if len(parts) > 4 else ""

    return sorted(names, key=time_order)


def oscar_label(source: str) -> str:
    parts = source.split("_")
    return parts[3] if len(parts) == 4 else f"{parts[3]} {parts[4].upper()}"


# ---------------------------------------------------------------------------
# Layout (pixel plan -> paper fractions; margins are zero so paper == figure)
# ---------------------------------------------------------------------------

WIDTH = 880  # narrow canvas: text prints larger when the figure is scaled to the page width
ROW_PX = 27  # height per category slot in the other-sources chart
OSCAR_PLOT_PX = 330
OSCAR_XLABEL_PX = 52
OTHER_AXIS_PX = 62
TOP_PX = 22  # top padding
TITLE_BLOCK_PX = 66  # centered title + subtitle + breathing room
FOOTER_PX = 78  # legend (color -> name mapping) + rule-order note
BOTTOM_PX = 12

# Horizontal plan (paper fractions)
OSCAR_PLOT_X = [100 / WIDTH, 1 - 14 / WIDTH]
OTHER_PLOT_X = [222 / WIDTH, 1 - 92 / WIDTH]
OTHER_GROUP_LABEL_X = 8 / WIDTH
OTHER_ROW_LABEL_X = 26 / WIDTH
OTHER_REMOVED_X = 1 - 78 / WIDTH

# Type scale (px at canvas scale): 12 is the minimum, 14 for axis titles and group headings, 16 for the title
FS_TICK = FS_LEGEND = FS_SUBTITLE = FS_SEG = FS_ROW = FS_SMALL = 12
FS_AXIS_TITLE = FS_GROUP = 14
FS_TITLE = 16

RULE_ORDER_NOTE = {
    "oscar": "Segments are stacked in rule-application order (bottom to top)",
    "other": "Segments are stacked in rule-application order (left to right)",
}


class LayoutRow(NamedTuple):
    """One category slot (top -> bottom) of the other-sources chart."""

    category: str  # unique y-axis category
    kind: str  # "group" header, "spacer" or "row" (a source)
    text: str  # header / row label
    data: dict | None  # source data for "row" slots


def other_layout_rows(others: list[dict]) -> list[LayoutRow]:
    by_source = {r["source"]: r for r in others}
    layout: list[LayoutRow] = []
    for group_idx, (group, items) in enumerate(SOURCE_GROUPS):
        if group_idx > 0:
            layout.append(LayoutRow(" " * (group_idx + 1), "spacer", "", None))
        layout.append(LayoutRow(f"group-{group_idx}", "group", group, None))
        members = [(by_source[source], label) for source, label in items]
        members.sort(key=lambda m: (-(m[0]["share"]["dup"]) if m[0]["share"] else 1, m[1]))
        for data, label in members:
            layout.append(LayoutRow(data["source"], "row", label, data))
    return layout


def add_title(
    annotations: list, plan: dict, frac: Callable[[float], float], title: str, subtitle: str
) -> None:
    """Centered figure title with a muted one-line subtitle (shared by both charts)."""
    annotations.append(
        dict(
            xref="paper",
            yref="paper",
            x=0.5,
            y=frac(plan["title"]),
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=FS_TITLE, color=INK),
            text=f"<b>{title}</b>",
        )
    )
    annotations.append(
        dict(
            xref="paper",
            yref="paper",
            x=0.5,
            y=frac(plan["title"] + 26),
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=FS_SUBTITLE, color=MUTED),
            text=subtitle,
        )
    )


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def add_oscar_panel(fig, annotations, shapes, plan, frac, oscar):
    annual = [r for r in oscar if "_q" not in r["source"]]
    quarterly = [r for r in oscar if "_q" in r["source"]]
    categories = (
        [oscar_label(r["source"]) for r in annual]
        + [" "]
        + [oscar_label(r["source"]) for r in quarterly]
    )
    ordered = annual + [None] + quarterly  # None = gap between annual and quarterly
    n_labelled_annual = min(3, len(annual))

    for rule in RULES:
        ys, texts = [], []
        for i, r in enumerate(ordered):
            if r is None:
                ys.append(None)
                texts.append("")
                continue
            value = 100 * r["share"][rule]
            ys.append(value)
            # label the concatenated-word share in the first three (2014-2016) snapshots
            texts.append(f"{value:.0f}" if rule == "concat" and i < n_labelled_annual else "")
        fig.add_trace(
            go.Bar(
                x=categories,
                y=ys,
                width=0.86,
                name=RULE_NAMES[rule],
                legendgroup=rule,
                marker=dict(color=RULE_COLORS[rule], line=dict(color=SURFACE, width=1.5)),
                text=texts,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=FS_SEG, color=readable_text_color(RULE_COLORS[rule])),
                hovertemplate="%{x}<br>" + RULE_NAMES[rule] + ": %{y:.1f}%<extra></extra>",
                showlegend=True,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[" "],
            y=[0],
            mode="markers",
            marker=dict(opacity=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # annotations use category *indices*: strings such as "2014" would be parsed as numbers
    for i, r in enumerate(ordered):
        if r is None:
            continue
        annotations.append(
            dict(
                xref="x",
                yref="paper",
                x=i,
                y=frac(plan["removed"]),
                text=f"{r['removed_pct']:.1f}",
                showarrow=False,
                yanchor="top",
                font=dict(size=FS_SMALL, color=INK2),
            )
        )
    # sits just above the axis top so it clears the "100" tick label
    annotations.append(
        dict(
            xref="paper",
            yref="paper",
            x=OSCAR_PLOT_X[0] - 0.012,
            y=frac(plan["plot"][0] - 16),
            text="Removed,<br>% of Units",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            align="right",
            font=dict(size=FS_SMALL, color=INK2),
        )
    )
    for label, first, last in (
        ("Annual Snapshots", 0, len(annual) - 1),
        ("Quarterly Snapshots", len(annual) + 1, len(categories) - 1),
    ):
        annotations.append(
            dict(
                xref="x",
                yref="paper",
                x=(first + last) / 2,
                y=frac(plan["groups"] + 6),
                text=label,
                showarrow=False,
                yanchor="top",
                font=dict(size=FS_AXIS_TITLE, color=INK2),
            )
        )
        shapes.append(
            dict(
                type="line",
                xref="x",
                yref="paper",
                x0=first - 0.45,
                x1=last + 0.45,
                y0=frac(plan["groups"]),
                y1=frac(plan["groups"]),
                line=dict(color=BASE, width=1),
            )
        )
    add_title(
        annotations,
        plan,
        frac,
        "Removal Reasons in Community-OSCAR Snapshots",
        f"{len(oscar)} snapshots, 2014 to 2024 Q3 · share of removed text units attributed to each rule",
    )

    plot_top, plot_bottom = plan["plot"]
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=categories,
        tickangle=-45,
        tickfont=dict(size=FS_TICK, color=INK2),
        ticks="",
        showgrid=False,
        linecolor=BASE,
        linewidth=1,
        domain=OSCAR_PLOT_X,
    )
    fig.update_yaxes(
        range=[0, 100],
        tickvals=[0, 50, 100],
        ticks="",
        title_text="% of Removed Text Units",
        title_font=dict(size=FS_AXIS_TITLE, color=INK2),
        title_standoff=8,
        tickfont=dict(size=FS_TICK, color=MUTED),
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=False,
        domain=[frac(plot_bottom), frac(plot_top)],
    )


def add_other_panel(fig, annotations, plan, frac, others):
    layout = other_layout_rows(others)
    categories = [slot.category for slot in layout]
    n_sources = sum(1 for slot in layout if slot.data)

    for rule in RULES:
        xs, labels = [], []
        for slot in layout:
            r = slot.data
            if r is None or r["share"] is None:
                xs.append(None)
                labels.append("")
                continue
            value = 100 * r["share"][rule]
            xs.append(value)
            is_largest_rule = rule == max(RULES, key=lambda other_rule: r["share"][other_rule])
            labels.append(f"{value:.1f}%" if is_largest_rule and value >= 10 else "")
        fig.add_trace(
            go.Bar(
                y=categories,
                x=xs,
                width=0.62,
                orientation="h",
                name=RULE_NAMES[rule],
                legendgroup=rule,
                marker=dict(color=RULE_COLORS[rule], line=dict(color=SURFACE, width=1.5)),
                text=labels,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=FS_SEG, color=readable_text_color(RULE_COLORS[rule])),
                hovertemplate="%{y}<br>" + RULE_NAMES[rule] + ": %{x:.1f}%<extra></extra>",
                showlegend=True,
            )
        )
    # force every category (headers, spacers, zero-removal rows) to exist
    fig.add_trace(
        go.Scatter(
            x=[0] * len(categories),
            y=categories,
            mode="markers",
            marker=dict(opacity=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    for slot in layout:
        if slot.kind == "group":
            annotations.append(
                dict(
                    xref="paper",
                    yref="y",
                    x=OTHER_GROUP_LABEL_X,
                    y=slot.category,
                    xanchor="left",
                    text=f"<b>{slot.text}</b>",
                    showarrow=False,
                    font=dict(size=FS_GROUP, color=INK),
                )
            )
        elif slot.kind == "row":
            r = slot.data
            annotations.append(
                dict(
                    xref="paper",
                    yref="y",
                    x=OTHER_ROW_LABEL_X,
                    y=slot.category,
                    xanchor="left",
                    text=slot.text,
                    showarrow=False,
                    font=dict(size=FS_ROW, color=INK2),
                )
            )
            if r["share"] is None:
                annotations.append(
                    dict(
                        xref="x",
                        yref="y",
                        x=0.8,
                        y=slot.category,
                        text="<i>No text units removed</i>",
                        showarrow=False,
                        xanchor="left",
                        font=dict(size=FS_SEG, color=MUTED),
                    )
                )
            annotations.append(
                dict(
                    xref="paper",
                    yref="y",
                    x=OTHER_REMOVED_X,
                    y=slot.category,
                    xanchor="left",
                    text=f"{r['removed_pct']:.1f}",
                    showarrow=False,
                    font=dict(size=FS_ROW, color=INK2),
                )
            )
    annotations.append(
        dict(
            xref="paper",
            yref="paper",
            x=OTHER_REMOVED_X,
            y=frac(plan["header"]),
            text="Removed,<br>% of Units",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            font=dict(size=FS_SMALL, color=INK2),
        )
    )
    add_title(
        annotations,
        plan,
        frac,
        "Removal Reasons Across Corpus Sources",
        f"{n_sources - 1} collections plus pooled Community-OSCAR · sorted by duplicate share "
        "within each group",
    )

    plot_top, plot_bottom = plan["plot"]
    fig.update_xaxes(
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        ticks="",
        title_text="% of Removed Text Units",
        title_font=dict(size=FS_AXIS_TITLE, color=INK2),
        title_standoff=8,
        tickfont=dict(size=FS_TICK, color=MUTED),
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        linecolor=BASE,
        linewidth=1,
        domain=OTHER_PLOT_X,
    )
    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=categories,
        autorange="reversed",
        showticklabels=False,
        ticks="",
        showgrid=False,
        showline=False,
        domain=[frac(plot_bottom), frac(plot_top)],
    )


def build_figure(kind: str, oscar: list[dict], others: list[dict]) -> go.Figure:
    """kind: 'oscar' (Community-OSCAR snapshots) or 'other' (all other sources)."""
    # ---- vertical plan in px from the top ----
    plan: dict[str, Any] = {}
    cursor = TOP_PX
    plan["title"] = cursor
    cursor += TITLE_BLOCK_PX
    if kind == "oscar":
        plan["groups"] = cursor
        cursor += 30
        plan["removed"] = cursor
        cursor += 24
        plan["plot"] = (cursor, cursor + OSCAR_PLOT_PX)
        cursor += OSCAR_PLOT_PX + OSCAR_XLABEL_PX + 10
    else:
        plan["header"] = cursor
        cursor += 34
        plot_px = ROW_PX * len(other_layout_rows(others))
        plan["plot"] = (cursor, cursor + plot_px)
        cursor += plot_px + OTHER_AXIS_PX
    plan["footer"] = cursor
    cursor += FOOTER_PX
    height = cursor + BOTTOM_PX

    def frac(px: float) -> float:
        return 1 - px / height

    fig = make_subplots(rows=1, cols=1)
    annotations: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    if kind == "oscar":
        add_oscar_panel(fig, annotations, shapes, plan, frac, oscar)
    else:
        add_other_panel(fig, annotations, plan, frac, others)

    # ---- footer: color -> name mapping + rule-order note (no figure title; the caption carries it) ----
    annotations.append(
        dict(
            xref="paper",
            yref="paper",
            x=0.5,
            y=frac(plan["footer"] + 50),
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=FS_SEG, color=MUTED),
            text=RULE_ORDER_NOTE[kind],
        )
    )
    fig.update_layout(
        barmode="stack",
        uniformtext=dict(minsize=FS_SEG, mode="show"),  # never auto-shrink the in-bar labels
        font=dict(family=FONT, size=FS_TICK, color=INK2),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        width=WIDTH,
        height=height,
        margin=dict(t=0, b=0, l=0, r=0, autoexpand=False),  # paper == figure: pixel plan maps 1:1
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            yref="container",
            y=frac(plan["footer"] + 10),
            yanchor="top",
            font=dict(size=FS_LEGEND, color=INK2),
            itemsizing="constant",
            entrywidth=0,
            tracegroupgap=0,
        ),
        annotations=annotations,
        shapes=shapes,
    )
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    data_root = sys.argv[1] if len(sys.argv) > 1 else DATA_ROOT
    out_dir = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)

    oscar = [load_source(data_root, source) for source in oscar_sources(data_root)]
    others = [
        load_source(data_root, source)
        for _, items in SOURCE_GROUPS
        for source, _ in items
        if source != POOLED_OSCAR
    ]
    print(
        f"Loaded {len(oscar)} Community-OSCAR snapshots + {len(others)} other sources "
        f"= {len(oscar) + len(others)} sources"
    )
    pooled = pool_sources(oscar, POOLED_OSCAR)
    print(
        f"Pooled Community-OSCAR: {pooled['dropped']:,} of {pooled['total']:,} units removed "
        f"({pooled['removed_pct']:.2f}%); "
        + ", ".join(f"{rule} {100 * pooled['share'][rule]:.1f}%" for rule in RULES)
    )
    others.append(pooled)

    for kind, filename in OUTPUT_FILENAMES.items():
        save_figure(build_figure(kind, oscar, others), os.path.join(out_dir, filename))


if __name__ == "__main__":
    main()
