"""Base spider for the European Parliament Open Data API v2."""

from collections.abc import AsyncGenerator
from math import ceil
from urllib.parse import urlencode

import orjson
import scrapy
from glom import glom
from scrapy.exceptions import CloseSpider
from scrapy.http import Response

from modern_greek_scraper.constants import (
    PRIORITY_DOCUMENT_DOWNLOAD,
    PRIORITY_FILE_CONTENT_EXTRACTION,
    PRIORITY_URL_DEDUPLICATION,
    PRIORITY_URL_HASH,
)
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.decorators import (
    handle_pagination_parse_errors,
    handle_parse_errors,
)
from modern_greek_scraper.spiders.pagination import PaginationSpider

__all__ = ["EuroparlBaseSpider"]

DOWNLOAD_BASE = "https://data.europarl.europa.eu"

_QUERY_PARAMS = {
    "format": "application/ld+json",
    "language": "el",
}


class EuroparlBaseSpider(PaginationSpider):
    """
    Base spider for all European Parliament Open Data API sources.

    Flow:
        start()          → yield first listing request (via PaginationSpider)
        parse()          → paginate using meta.total; stop when fetched >= total_records
        parse_record()   → fetch and yield a single document detail node

    Pagination strategy:
        The EP API may return meta.total on listing responses. When present, total_pages
        and total_records are set on the first page and used by _create_pagination_request().
        When absent, pagination continues open-endedly until the API returns a 204 response.
        No parliamentary-term filter is applied — omitting it returns all terms combined.
    """

    use_playwright = True  # required for the Spider to work with Proxy API, which is necessary to avoid IP blocking by the EP API

    custom_settings = {
        "ITEM_PIPELINES": {
            "modern_greek_scraper.pipelines.hashing.URLHashPipeline": PRIORITY_URL_HASH,
            "modern_greek_scraper.pipelines.url_deduplication.URLDeduplicationPipeline": PRIORITY_URL_DEDUPLICATION,
            "modern_greek_scraper.pipelines.document_download.DocumentDownloadPipeline": PRIORITY_DOCUMENT_DOWNLOAD,
            "modern_greek_scraper.pipelines.file_extraction.FileContentExtractionPipeline": PRIORITY_FILE_CONTENT_EXTRACTION,
        },
    }

    # -------------------------------------------------------------------------
    # URL helpers
    # -------------------------------------------------------------------------

    def _build_next_url(self, next_page: int) -> str:
        return (
            f"{self.base_url}?{urlencode(_QUERY_PARAMS)}"
            f"&{urlencode({'limit': self.page_size, 'offset': (next_page - 1) * self.page_size})}"
        )

    def _record_url(self, resource_id: str) -> str:
        return f"{self.base_url}/{resource_id}?{urlencode(_QUERY_PARAMS)}"

    # -------------------------------------------------------------------------
    # start
    # -------------------------------------------------------------------------

    async def start(self) -> AsyncGenerator[scrapy.Request]:
        await self.init_pagination_checkpoint()
        start_page = await self.get_start_page(self.base_url)
        yield scrapy.Request(
            url=self._build_next_url(start_page),
            callback=self.parse,
            errback=self.parse_errback,
            meta=self.get_request_meta(page_no=start_page),
        )

    # -------------------------------------------------------------------------
    # Stage 1 — paginate
    # -------------------------------------------------------------------------

    @handle_pagination_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item | scrapy.Request]:
        """Paginate listing using meta.total (or until 204) dispatching a detail request per record."""
        page_no: int = response.meta["page_no"]

        # Playwright raises NS_BINDING_ABORTED on 204 rather than returning a response,
        # so this branch is reached only when running without Playwright or with a future
        # handler that surfaces 204 normally. The Playwright case is handled in parse_errback.
        if response.status == 204:
            self.logger.info(f"Received 204 on page {page_no} — pagination complete")
            self._log_pagination_complete()
            await self.delete_checkpoint(self.base_url)
            return

        data = orjson.loads(response.text)
        records = glom(data, "data", default=[])
        total = glom(data, "meta.total", default=None)

        if not records and page_no == 1:
            raise CloseSpider(
                f"No records on first page of {self.name} — API response may have changed"
            )

        if total is not None and self.total_records is None:
            self.total_records = total
            self.total_pages = ceil(total / self.page_size)
            self.logger.info(f"Total records: {total}, pages: {self.total_pages}")

        self.logger.debug(
            f"Page {page_no}/{self.total_pages or '?'}: dispatching {len(records)} detail requests"
        )

        for record in records:
            resource_id = glom(record, "identifier", default=None)
            if not resource_id:
                continue
            yield scrapy.Request(
                url=self._record_url(resource_id),
                callback=self.parse_record,
                meta=self.get_request_meta(listing_record=record, page_no=page_no),
            )

        await self.update_checkpoint(self.base_url, page_no)

        if self.total_pages is not None:
            next_request = self._create_pagination_request(page_no, self.total_pages)
        else:
            next_page = page_no + 1
            self.logger.debug(f"meta.total absent — fetching page {next_page} (open-ended)")
            next_request = scrapy.Request(
                url=self._build_next_url(next_page),
                callback=self.parse,
                errback=self.parse_errback,
                meta=self.get_request_meta(page_no=next_page),
            )

        if next_request:
            yield next_request
        else:
            self._log_pagination_complete()
            await self.delete_checkpoint(self.base_url)

    # -------------------------------------------------------------------------
    # Pagination errback — handles download errors after retries exhausted
    # -------------------------------------------------------------------------

    async def parse_errback(self, failure):
        """
        Called when a pagination request fails after all retries are exhausted.

        The EP API signals end-of-pagination with HTTP 204, but Playwright aborts
        navigation on empty responses (NS_BINDING_ABORTED) — both our custom handler
        and the base scrapy-playwright handler raise on 204 rather than returning a
        response (confirmed by scrapy-playwright PR #292). Retrying is futile.

        Instead, NS_BINDING_ABORTED on a pagination URL is treated as a 204 signal
        and pagination-complete logic runs directly here. Any other error is re-raised.
        """
        page_no: int = failure.request.meta.get("page_no", "?")
        if "NS_BINDING_ABORTED" not in str(failure.value):
            failure.raiseException()
        self.logger.info(
            f"Received NS_BINDING_ABORTED on page {page_no} — treating as 204, pagination complete"
        )
        self._log_pagination_complete()
        await self.delete_checkpoint(self.base_url)

    # -------------------------------------------------------------------------
    # Stage 2 — record detail
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse_record(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """Parse a detail response, resolve the best file URL, and yield the node as an item."""
        nodes = glom(orjson.loads(response.text), "data", default=[])
        if not nodes:
            self.logger.warning(f"Empty data in response: {response.url}")
            return

        node = nodes[0]
        listing_record = glom(response.meta, "listing_record", default={})
        item = SchemaInferredItem.from_dict(
            {"listing_record": listing_record, "record": node, **self.pick_file_url(node)}
        )
        yield self.add_source_metadata(item, response)

    # -------------------------------------------------------------------------
    # File URL resolution
    # -------------------------------------------------------------------------

    def pick_file_url(self, node: dict) -> dict:
        """
        Return file URL fields from is_realized_by[].is_embodied_by[].

        Prefers DOCX over PDF. Always returns both keys, one of which will be None.
        """
        embodiments = [
            emb
            for realization in glom(node, "is_realized_by", default=[])
            for emb in glom(realization, "is_embodied_by", default=[])
        ]

        for emb in embodiments:
            if glom(emb, "format", default="").lower().endswith("docx"):
                url = f"{DOWNLOAD_BASE}/{glom(emb, 'is_exemplified_by').lstrip('/')}"
                return {"file_url_docx": url, "file_url_pdf": None}

        for emb in embodiments:
            if glom(emb, "format", default="").lower().endswith("pdf"):
                url = f"{DOWNLOAD_BASE}/{glom(emb, 'is_exemplified_by').lstrip('/')}"
                return {"file_url_docx": None, "file_url_pdf": url}

        return {"file_url_docx": None, "file_url_pdf": None}
