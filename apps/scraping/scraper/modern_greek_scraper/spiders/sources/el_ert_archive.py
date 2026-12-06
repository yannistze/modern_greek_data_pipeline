"""Spider for Greek-language media archive records from archive.ert.gr via Common Crawl."""

from typing import Any

from parsel import Selector

from modern_greek_scraper.spiders.common_crawl import CommonCrawlSpider

_LABEL_MAP: dict[str, str] = {
    "Κωδικός Τεκμηρίου": "document_code",
    "Τύπος ψηφιακού αρχείου": "digital_type",
    "Τίτλος": "title",
    "Χρονολογία Παραγωγής": "production_date",
    "Ημερομηνία Πρώτης Προβολής": "first_broadcast_date",
    "Σκοπός": "purpose",
    "Είδος": "genre",
    "Χαρακτηρισμός": "classification",
    "Κατηγορία": "category",
    "Περίληψη": "summary",
    "Περιγραφή Περιεχομένου": "content_description",
    "Θεματική Κατηγορία": "thematic_category",
    "Θεματικοί Όροι": "thematic_terms",
    "Αναφορές": "references",
    "Γεωγραφικός Προσδιορισμός": "geographic_location",
    "Γλώσσα Περιεχομένου": "content_language",
    "Δημιουργός": "creator",
    "Συντελεστές": "contributors",
    "Σχετικά Θέματα": "related_topics",
    "Δικαιώματα": "rights",
    "Διάρκεια": "duration",
    "Φυσικά – Τεχνικά Χαρακτηριστικά": "technical_specs",
    "Χρηματοδότηση Ψηφιοποίησης/Τεκμηρίωσης": "digitization_funding",
    "Τελευταία Ενημέρωση": "last_updated",
}


class ElErtArchiveSpider(CommonCrawlSpider):
    """
    Fetches Greek-language media archive records from archive.ert.gr via Common Crawl.

    CDX is queried for the full domain. Pages without a #HiddenDiv block are
    skipped. Article pages extract all structured metadata from #HiddenDiv,
    which contains labelled <p><strong>Label</strong><br/>Value</p> pairs.

    Source: https://archive.ert.gr
    """

    name = "el_ert_archive"

    def parse_warc_response(self, html: str) -> dict[str, Any] | None:
        sel = Selector(text=html)

        # Require schema.org Article + #HiddenDiv — skip non-article pages
        if not sel.css("article[itemtype='https://schema.org/Article']"):
            return None

        hidden_div = sel.css("div#HiddenDiv")
        if not hidden_div:
            return None

        article: dict[str, Any] = {}

        article["video_url"] = sel.css("div.td-post-content p iframe::attr(src)").get()

        # #HiddenDiv structured metadata
        for p in hidden_div.css("p"):
            label = p.css("strong::text").get(default="").strip()
            if label not in _LABEL_MAP:
                continue

            all_text = p.css("::text").getall()
            label_text = p.css("strong::text").getall()
            value = " ".join(t for t in all_text if t not in label_text).strip()

            article[_LABEL_MAP[label]] = value or None

        if not article.get("summary") and not article.get("content_description"):
            return None

        return {"article": article}
