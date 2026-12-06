"""Plotly colors and axis styling shared by the chart scripts."""

import re

import plotly.colors
import plotly.graph_objects as go

# Axis styling: a black axis line, without / with a light grid.
PLAIN_AXIS = dict(showgrid=False, linecolor="black", linewidth=1)
GRID_AXIS = dict(showgrid=True, gridcolor="#e0e0e0", linecolor="black", linewidth=1)


# Type scale (px at canvas scale), shared by the dissertation charts: 12 is the minimum size, with a 2-step increase for
# each level (axis and panel titles, then the title). The charts are scaled to the page width, so keep the canvases narrow.
FONT_SIZE_LABEL = 12  # tick labels, value labels, legend entries, subtitle
FONT_SIZE_AXIS_TITLE = 14  # axis titles, panel titles and row headings
FONT_SIZE_TITLE = 16
TITLE_TOP_PX = 22  # distance from the top edge of the canvas to the top of the title


def base_layout(
    title: str,
    width: int,
    height: int,
    margin: dict,
    title_size: int = FONT_SIZE_TITLE,
    font_size: int = FONT_SIZE_LABEL,
    **extra,
) -> dict:
    """Layout arguments common to the charts: a centred title, white background, size, margin and base font size.

    The title is pinned `TITLE_TOP_PX` from the top edge of the canvas, so that it never collides with panel titles
    however tall the top margin is. Pass the result to `fig.update_layout(**base_layout(...))`; `extra` adds the
    chart-specific arguments (legend, ...).
    """
    return dict(
        title=dict(
            text=title,
            font=dict(size=title_size),
            x=0.5,
            xanchor="center",
            yref="container",
            y=1 - TITLE_TOP_PX / height,
            yanchor="top",
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        width=width,
        height=height,
        margin=margin,
        font=dict(size=font_size),
        **extra,
    )


def style_panel_titles(fig: go.Figure, selector: dict | None = None) -> None:
    """Set the subplot titles (annotations) to the axis-title size. `selector` limits it to some annotations, so that
    in-chart callouts keep their own size."""
    fig.update_annotations(selector=selector, font=dict(size=FONT_SIZE_AXIS_TITLE))


def centered_on_canvas_x(width: int, margin: dict) -> float:
    """Paper x of the horizontal centre of the canvas (a legend with x=0.5 would sit at the centre of the plot area)."""
    left, right = float(margin["l"]), float(margin["r"])
    return 0.5 - (left - right) / 2 / (width - left - right)


def darkmint_at(t: float) -> str:
    """Sample the Darkmint colorscale at position t in [0, 1] (0 = lightest)."""
    colors: list[str] = plotly.colors.sample_colorscale(
        plotly.colors.get_colorscale("Darkmint"), [t]
    )
    return colors[0]


def darkmint_color(rank: int, n: int) -> str:
    """Darkmint shade for item `rank` of `n`: rank 0 -> lightest, rank n-1 -> darkest."""
    return darkmint_at(rank / max(n - 1, 1))


def readable_text_color(color: str) -> str:
    """Dark or white text, whichever is legible on an 'rgb(r, g, b)' or '#rrggbb' background."""
    if color.startswith("#"):
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    else:
        r, g, b = map(int, re.findall(r"\d+", color))
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255
    return "#1a1a1a" if luminance > 0.45 else "white"
