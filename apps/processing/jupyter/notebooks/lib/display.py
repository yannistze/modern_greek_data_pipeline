import json

_WIDTH = 59


def _format(item) -> str:
    if isinstance(item, str):
        return item
    try:
        return json.dumps(item, indent=2, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(item)


def section(title: str, *items) -> None:
    """
    Print a titled section with a consistent border.

    Strings are printed as-is. All other objects (dicts, Polars schemas,
    etc.) are serialised to indented JSON via json.dumps.

    Args:
        title:  Section heading shown after the leading dashes.
        *items: Values to print inside the section.
    """
    header = f"── {title} "
    print()
    print(header + "─" * max(0, _WIDTH - len(header)))
    for item in items:
        print(_format(item))
    print("─" * _WIDTH)
    print()
