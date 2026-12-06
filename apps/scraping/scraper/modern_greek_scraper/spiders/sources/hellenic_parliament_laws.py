"""Spider for Greek laws from Hellenic Parliament API with pagination support."""

from collections.abc import AsyncGenerator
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
from modern_greek_scraper.spiders.decorators import handle_pagination_parse_errors
from modern_greek_scraper.spiders.pagination import PaginationSpider


class HellenicParliamentLawsSpider(PaginationSpider):
    """
    Scrapes Greek laws from Hellenic Parliament API with checkpoint tracking.

    API Response Structure:
        {
            "TotalRecords": 2824,
            "TotalPages": 2824,
            "PageNo": 1,
            "PageSize": 1,
            "Data": [...]  # Array of law records
        }
    """

    name = "hellenic_parliament_laws"
    use_playwright = True

    custom_settings = {
        "ITEM_PIPELINES": {
            # Hash URLs before deduplication check
            "modern_greek_scraper.pipelines.hashing.URLHashPipeline": PRIORITY_URL_HASH,
            "modern_greek_scraper.pipelines.url_deduplication.URLDeduplicationPipeline": PRIORITY_URL_DEDUPLICATION,
            "modern_greek_scraper.pipelines.document_download.DocumentDownloadPipeline": PRIORITY_DOCUMENT_DOWNLOAD,
            "modern_greek_scraper.pipelines.file_extraction.FileContentExtractionPipeline": PRIORITY_FILE_CONTENT_EXTRACTION,
            # Hash content after extraction (ContentHashPipeline runs at PRIORITY_CONTENT_HASH from global settings)
        },
    }

    def _build_next_url(self, next_page: int) -> str:
        """
        Build the URL for the next page.
        """
        params = {
            **self.spider_config.get_params(),
            "pageNo": next_page,
            "PageSize": self.page_size,
        }
        return f"{self.base_url}?{urlencode(params)}"

    @handle_pagination_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item | scrapy.Request]:
        """
        Parse API response and handle pagination.
        """
        json_text = response.css("pre::text").get(default=response.text).strip()

        data = orjson.loads(json_text)
        current_page = response.meta.get("page_no", 1)

        if self.total_pages is None:
            self.total_pages = glom(data, "TotalPages", default=0)
            self.total_records = glom(data, "TotalRecords", default=0)

        records = glom(data, "Data", default=[])

        if not records:
            raise CloseSpider(
                f"No records found on page {current_page} — API response may have changed"
            )

        self.logger.info(
            f"Page {current_page}/{self.total_pages}: Processing {len(records)} records"
        )

        for record in records:
            if not isinstance(record, dict):
                self.logger.warning(f"Skipping non-dict record: {type(record).__name__}")
                continue
            yield self.parse_record(record, response)

        await self.update_checkpoint(self.base_url, current_page)

        pagination_request = self._create_pagination_request(current_page, self.total_pages or 0)
        if pagination_request:
            yield pagination_request
        else:
            self._log_pagination_complete()
            await self.delete_checkpoint(self.base_url)

    def parse_record(self, record: dict, response: Response) -> scrapy.Item:
        """
        Build item from a single law record.
        """
        item = SchemaInferredItem.from_dict(record)
        return self.add_source_metadata(item, response)
