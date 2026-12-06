"""Spider for Hellenic Parliament Plenary Session records with pagination support."""

import re
from collections.abc import AsyncGenerator

import scrapy
from scrapy.http import Response

from modern_greek_scraper.constants import (
    PRIORITY_DOCUMENT_DOWNLOAD,
    PRIORITY_FILE_CONTENT_EXTRACTION,
    PRIORITY_URL_DEDUPLICATION,
    PRIORITY_URL_HASH,
)
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.decorators import handle_parse_errors
from modern_greek_scraper.spiders.pagination import PaginationSpider

_LAST_PAGE_RE = re.compile(r"[?&]pageNo=(\d+)")


class HellenicParliamentPlenarySessionsSpider(PaginationSpider):
    """
    Scrapes Hellenic Parliament Plenary Session records with checkpoint tracking.

    Source: https://www.hellenicparliament.gr/Praktika/Synedriaseis-Olomeleias
    Pagination: ?pageNo=N (10 records per page)

    Each row yields:
        date            - Session date (dd/mm/yyyy)
        period          - Parliamentary period label
        synodos         - Parliamentary term label
        session_title   - Short session identifier (e.g. "ΠΑ")
        session_url     - Relative URL to session detail page
        session_record  - GUID extracted from session detail URL
        video_links     - List of video archive URLs (may be empty)
        docx_url        - URL of the session transcript .docx file (may be None)
    """

    name = "hellenic_parliament_plenary_sessions"
    use_playwright = True

    custom_settings = {
        "ITEM_PIPELINES": {
            "modern_greek_scraper.pipelines.hashing.URLHashPipeline": PRIORITY_URL_HASH,
            "modern_greek_scraper.pipelines.url_deduplication.URLDeduplicationPipeline": PRIORITY_URL_DEDUPLICATION,
            "modern_greek_scraper.pipelines.document_download.DocumentDownloadPipeline": PRIORITY_DOCUMENT_DOWNLOAD,
            "modern_greek_scraper.pipelines.file_extraction.FileContentExtractionPipeline": PRIORITY_FILE_CONTENT_EXTRACTION,
        },
    }

    def _build_next_url(self, next_page: int) -> str:
        """
        Build the URL for the next page.
        """
        return f"{self.base_url}?pageNo={next_page}"

    def _parse_total_pages(self, response: Response) -> int | None:
        """
        Extract total page count from the last-page pagination link.
        """
        last_page_href = response.css("a[title='Τελευταία σελίδα']::attr(href)").get()
        if not last_page_href:
            return None
        match = _LAST_PAGE_RE.search(last_page_href)
        if match:
            return int(match.group(1))
        return None

    @handle_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item | scrapy.Request]:
        """
        Parse plenary sessions listing page and handle pagination.
        """
        current_page = response.meta.get("page_no", 1)

        if self.total_pages is None:
            self.total_pages = self._parse_total_pages(response)
            if self.total_pages:
                self.logger.info(f"Total pages: {self.total_pages}")
            else:
                self.logger.error("Could not extract total pages — page structure may have changed")

        rows = response.css("table.grid tbody tr:not(.tablefooter)")

        if not rows:
            self.logger.warning(f"No rows found on page {current_page}")
            return

        self.logger.info(f"Page {current_page}/{self.total_pages}: Processing {len(rows)} rows")

        for row in rows:
            item = self.parse_record(row, response)
            if item:
                yield item

        await self.update_checkpoint(self.base_url, current_page)

        pagination_request = self._create_pagination_request(current_page, self.total_pages or 0)
        if pagination_request:
            yield pagination_request
        else:
            self._log_pagination_complete()
            await self.delete_checkpoint(self.base_url)

    def parse_record(self, row: scrapy.Selector, response: Response) -> scrapy.Item | None:
        """
        Extract fields from a table row and build item.
        """
        cells = row.css("td")
        if len(cells) < 7:
            return None

        session_url = cells[3].css("a::attr(href)").get(default="").strip()
        match = re.search(r"sessionRecord=([a-f0-9\-]+)", session_url) if session_url else None

        record = {
            "date": cells[0].css("::text").get(default="").strip(),
            "period": cells[1].css("::text").get(default="").strip(),
            "synodos": cells[2].css("::text").get(default="").strip(),
            "session_title": cells[3].css("a::text").get(default="").strip(),
            "session_url": session_url,
            "session_record": match.group(1) if match else "",
            "video_links": cells[4].css("a::attr(href)").getall(),
            "docx_url": cells[6].css("a::attr(href)").get(),
        }

        item = SchemaInferredItem.from_dict(record)
        return self.add_source_metadata(item, response)
