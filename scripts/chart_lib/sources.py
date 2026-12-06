"""Corpus source naming shared by the chart scripts."""

OSCAR_SOURCE_PREFIX = "el_community_oscar_"

SOURCE_DISPLAY_NAMES: dict[str, str] = {
    "el_opus": "OPUS (el)",
    "el_europarl_adopted_texts": "European Parliament — Adopted Texts (el)",
    "el_europarl_committee_documents": "European Parliament — Committee Documents (el)",
    "el_europarl_documents": "European Parliament — Documents (el)",
    "el_europarl_plenary_documents": "European Parliament — Plenary Documents (el)",
    "el_wikipedia": "Wikipedia (el)",
    "el_wikibooks": "Wikibooks (el)",
    "el_wikinews": "Wikinews (el)",
    "el_wikiquote": "Wikiquote (el)",
    "el_wikisource": "Wikisource (el)",
    "el_wikiversity": "Wikiversity (el)",
    "el_wikivoyage": "Wikivoyage (el)",
    "hellenic_parliament_laws": "Hellenic Parliament — Laws",
    "hellenic_parliament_plenary_sessions": "Hellenic Parliament — Plenary Sessions",
    "gov_et_decrees": "Greek Government Gazette — Decrees",
    "gov_et_laws": "Greek Government Gazette — Laws",
    "el_ert_archive": "ERT Digital Archive",
}


def display_name(source: str) -> str:
    return SOURCE_DISPLAY_NAMES.get(source, source)


def oscar_year(source: str) -> str | None:
    """Year of a Community-OSCAR snapshot source (e.g. 'el_community_oscar_2021_q3' -> '2021'),
    or None if the source is not a Community-OSCAR snapshot."""
    if not source.startswith(OSCAR_SOURCE_PREFIX):
        return None
    return source[len(OSCAR_SOURCE_PREFIX) :][:4]
