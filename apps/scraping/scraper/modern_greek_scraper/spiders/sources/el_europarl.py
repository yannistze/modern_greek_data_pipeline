"""Spiders for Greek-language documents from the European Parliament Open Data API."""

from modern_greek_scraper.spiders.europarl import EuroparlBaseSpider


class ElEuroparlAdoptedTextsSpider(EuroparlBaseSpider):
    """
    Scrapes Greek-language EP adopted texts (resolutions, legislative texts).

    Source: https://data.europarl.europa.eu/api/v2/adopted-texts
    """

    name = "el_europarl_adopted_texts"


class ElEuroparlCommitteeDocumentsSpider(EuroparlBaseSpider):
    """
    Scrapes Greek-language EP committee documents via the Open Data API v2.

    Source: https://data.europarl.europa.eu/api/v2/committee-documents
    """

    name = "el_europarl_committee_documents"


class ElEuroparlDocumentsSpider(EuroparlBaseSpider):
    """
    Scrapes Greek-language EP documents via the Open Data API v2.

    Source: https://data.europarl.europa.eu/api/v2/documents
    """

    name = "el_europarl_documents"


class ElEuroparlPlenaryDocumentsSpider(EuroparlBaseSpider):
    """
    Scrapes Greek-language EP plenary documents via the Open Data API v2.

    Source: https://data.europarl.europa.eu/api/v2/plenary-documents
    """

    name = "el_europarl_plenary_documents"
