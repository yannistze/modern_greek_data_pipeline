"""Reading and writing Plotly figures (standard library only, so matplotlib-only scripts can use it)."""

import json
import re
import sys
import time

_NEW_PLOT_CALL = re.compile(r'Plotly\.newPlot\(\s*"[^"]+",\s*(?=\[)')
_WHITESPACE = re.compile(r"\s*")


def save_figure(fig, out_path: str, scale: int = 2, attempts: int = 3) -> None:
    """Write a Plotly figure to a static image and report where it went.

    kaleido drives a headless Chrome that can fail intermittently on a heavily loaded machine, so a failed export is
    retried (with exponential backoff) before the error is raised.
    """
    attempts = max(attempts, 1)
    for attempt in range(attempts):
        try:
            fig.write_image(out_path, scale=scale)
            break
        except Exception as error:
            if attempt == attempts - 1:
                raise
            print(
                f"Export of {out_path} failed ({error}); retrying ({attempt + 2}/{attempts})",
                file=sys.stderr,
            )
            time.sleep(2**attempt)
    print(f"Saved: {out_path}")


def load_embedded_figure(html_path: str) -> tuple[list[dict], dict]:
    """Return (traces, layout) of the Plotly figure embedded in a Plotly-generated HTML file.

    Uses the last `Plotly.newPlot("<id>", [...], {...})` call in the file.
    """
    with open(html_path, encoding="utf-8") as fh:
        html = fh.read()
    calls = list(_NEW_PLOT_CALL.finditer(html))
    if not calls:
        raise ValueError(f"No Plotly.newPlot call found in {html_path}")
    decoder = json.JSONDecoder()
    traces, end = decoder.raw_decode(html, calls[-1].end())
    whitespace = _WHITESPACE.match(html, html.index(",", end) + 1)
    assert whitespace is not None  # \s* matches the empty string, so this never fails
    layout_start = whitespace.end()
    layout, _ = decoder.raw_decode(html, layout_start)
    return traces, layout
