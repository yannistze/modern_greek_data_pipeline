"""Base spider for MediaWiki-based sites (Wikipedia, Wikibooks, etc.)."""

from collections.abc import AsyncGenerator
from urllib.parse import urlencode

import orjson
import scrapy
from glom import glom
from scrapy.http import Response

from modern_greek_scraper.constants import (
    FILE_EXT_DOCX,
    FILE_EXT_PDF,
    FILE_EXT_TXT,
    PRIORITY_DOCUMENT_DOWNLOAD,
    PRIORITY_FILE_CONTENT_EXTRACTION,
    PRIORITY_URL_DEDUPLICATION,
    PRIORITY_URL_HASH,
)
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.base import BaseSpider
from modern_greek_scraper.spiders.decorators import handle_parse_errors

__all__ = ["WikiMediaSpider"]

_QUERY_STATISTICS = {
    "action": "query",
    "meta": "siteinfo",
    "siprop": "statistics",
    "format": "json",
}

_QUERY_ALLPAGES = {
    "action": "query",
    "list": "allpages",
    "apnamespace": 0,  # main article namespace only (excludes talk, user, template, category, etc.)
    "aplimit": 100,  # max 500 without a bot account, 5000 with
    "apfilterredir": "nonredirects",  # skip redirect pages
    "format": "json",
}


_QUERY_ARTICLE = {
    "action": "query",
    "prop": "extracts|extlinks|info",
    "explaintext": True,  # plain text instead of HTML
    "exsectionformat": "plain",  # plain section headings instead of wikitext markers
    "inprop": "url",  # adds fullurl and editurl to info
    "format": "json",
}


class WikiMediaSpider(BaseSpider):
    """
    Base spider for MediaWiki-based sites via the Action API.

    Flow:
        start()            → fetches siteinfo statistics
        parse_statistics() → logs total article count, kicks off parse_pages()
        parse_pages()      → paginates through all article titles via allpages

    Subclasses must implement parse() to handle site-specific content extraction.
    base_url must point to the site's api.php endpoint (set via config.yaml).
    """

    custom_settings = {
        "ITEM_PIPELINES": {
            "modern_greek_scraper.pipelines.hashing.URLHashPipeline": PRIORITY_URL_HASH,
            "modern_greek_scraper.pipelines.url_deduplication.URLDeduplicationPipeline": PRIORITY_URL_DEDUPLICATION,
            "modern_greek_scraper.pipelines.document_download.DocumentDownloadPipeline": PRIORITY_DOCUMENT_DOWNLOAD,
            "modern_greek_scraper.pipelines.file_extraction.FileContentExtractionPipeline": PRIORITY_FILE_CONTENT_EXTRACTION,
        },
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total_articles: int | None = None
        self.enumerated_articles: int = 0

    # -------------------------------------------------------------------------
    # Entry point
    # -------------------------------------------------------------------------

    async def start(self) -> AsyncGenerator[scrapy.Request]:
        """
        Fetch siteinfo statistics first to log total article count.
        """
        url = f"{self.base_url}?{urlencode(_QUERY_STATISTICS)}"
        self.logger.info(f"Starting scrape from: {url}")
        yield scrapy.Request(url=url, callback=self.parse_statistics)

    # -------------------------------------------------------------------------
    # Stage 1 — site statistics
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse_statistics(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """
        Log total articles and kick off allpages enumeration.
        """
        data = orjson.loads(response.text)
        self.total_articles = glom(data, "query.statistics.articles", default=0)
        stats = glom(data, "query.statistics", default={})
        self.logger.info(
            f"Site statistics: {stats.get('pages', '?')} total pages, "
            f"{self.total_articles} articles (MediaWiki quality threshold), "
            f"{stats.get('edits', '?')} edits"
        )

        url = f"{self.base_url}?{urlencode(_QUERY_ALLPAGES)}"
        yield scrapy.Request(url=url, callback=self.parse_pages)

    # -------------------------------------------------------------------------
    # Stage 2 — article title enumeration
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse_pages(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """
        Enumerate article titles and yield a content request per article.
        """
        data = orjson.loads(response.text)

        pages = glom(data, "query.allpages", default=[])
        if not pages:
            self.logger.warning("Empty allpages batch — stopping pagination")
            return

        self.enumerated_articles += len(pages)
        self.logger.info(
            f"Processing batch of {len(pages)} titles (enumerated: {self.enumerated_articles})"
        )

        for page in pages:
            params = {**_QUERY_ARTICLE, "pageids": page["pageid"]}
            yield scrapy.Request(
                url=f"{self.base_url}?{urlencode(params)}",
                callback=self.parse,
            )

        continue_block = glom(data, "continue", default={})
        if continue_block:
            params = {**_QUERY_ALLPAGES, **continue_block}
            yield scrapy.Request(
                url=f"{self.base_url}?{urlencode(params)}",
                callback=self.parse_pages,
            )
        else:
            self.logger.info(
                f"Allpages enumeration complete. Total enumerated: {self.enumerated_articles}"
            )

    # -------------------------------------------------------------------------
    # Stage 3 — article content
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """
        Parse article content and yield item.
        """
        data = orjson.loads(response.text)

        for page in glom(data, "query.pages", default={}).values():
            all_extlinks = [link["*"] for link in glom(page, "extlinks", default=[])]
            record = {
                "pageid": glom(page, "pageid", default=None),
                "title": glom(page, "title", default=None),
                "length": glom(page, "length", default=None),
                "fullurl": glom(page, "fullurl", default=None),
                "content": glom(page, "extract", default=""),
                "extlinks": all_extlinks,
                "extlinks_pdf": [u for u in all_extlinks if u.lower().endswith(FILE_EXT_PDF)],
                "extlinks_docx": [u for u in all_extlinks if u.lower().endswith(FILE_EXT_DOCX)],
                "extlinks_txt": [u for u in all_extlinks if u.lower().endswith(FILE_EXT_TXT)],
            }
            item = SchemaInferredItem.from_dict(record)
            item = self.add_source_metadata(item, response)
            yield item
