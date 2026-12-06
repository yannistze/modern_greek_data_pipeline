"""Pagination-enabled spider with database checkpoint tracking."""

from collections.abc import AsyncGenerator

import scrapy

from modern_greek_scraper.config import ConfigManager
from modern_greek_scraper.db import PaginationCheckpoint
from modern_greek_scraper.spiders.base import BaseSpider

__all__ = ["PaginationSpider"]


class PaginationSpider(BaseSpider):
    """Spider with pagination checkpoint tracking for resumable scraping.

    Extends BaseSpider to track last successfully scraped page per URL,
    enabling resuming from checkpoints.

    Note: DocumentStore is automatically initialized by BasePipeline via Scrapy signals.
    This spider only needs to initialize PaginationCheckpoint.

    Usage:
        class MySpider(PaginationSpider):
            name = "my_spider"

            async def start_requests(self):
                await self.init_pagination_checkpoint()
                start_page = await self.get_start_page(self.base_url)
                # ... yield requests starting from start_page

            async def parse(self, response):
                # ... process items
                page_no = response.meta.get("page_no")
                await self.update_checkpoint(self.base_url, page_no)
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize spider with pagination checkpoint manager.
        """
        super().__init__(*args, **kwargs)

        config_manager = ConfigManager.get_instance()
        config = config_manager.get_config()

        if config.database is None:
            raise RuntimeError(
                f"Database configuration required for {self.__class__.__name__}. "
                "Please configure database settings in config.yaml"
            )

        if config.pagination is None:
            raise RuntimeError(
                f"Pagination configuration required for {self.__class__.__name__}. "
                "Please configure pagination settings in config.yaml"
            )

        self.page_size = config.pagination.page_size
        self.total_pages: int | None = None
        self.total_records: int | None = None
        self.logger.debug(f"Pagination checkpoint tracking enabled (page_size: {self.page_size})")

    async def init_pagination_checkpoint(self) -> None:
        """
        Initialize pagination checkpoint tracking.

        Call once at spider start, typically in start_requests().
        Note: DocumentStore is initialized automatically by BasePipeline.
        """
        await PaginationCheckpoint.initialize()
        self.logger.debug("PaginationCheckpoint initialized")

    async def get_start_page(self, url: str, default_page: int = 1) -> int:
        """
        Get starting page number from checkpoint or default.

        Returns default_page if no checkpoint exists or if the stored page_size
        differs from the current page_size (checkpoint invalidated).
        """
        last_page = await PaginationCheckpoint.get_last_page(url, self.page_size)
        if last_page is not None:
            start_page = last_page + 1
            self.logger.info(f"Resuming {url} from page {start_page} (last: {last_page})")
            return start_page

        self.logger.info(f"Starting {url} from page {default_page} (no checkpoint found)")
        return default_page

    async def update_checkpoint(self, url: str, page: int) -> None:
        """
        Update checkpoint after successfully scraping page.
        """
        await PaginationCheckpoint.update_last_page(url, self.name, page, self.page_size)

    async def delete_checkpoint(self, url: str) -> None:
        """
        Delete checkpoint for URL (useful for fresh start or completion).
        """
        await PaginationCheckpoint.delete_checkpoint(url)

    async def start(self) -> AsyncGenerator[scrapy.Request]:
        """
        Generate initial request from checkpoint or default page.
        """
        await self.init_pagination_checkpoint()

        start_page = await self.get_start_page(self.base_url, default_page=1)
        url = self._build_next_url(start_page)
        self.logger.debug(f"Starting scrape from: {url}")

        yield scrapy.Request(
            url=url,
            callback=self.parse,
            meta=self.get_request_meta(page_no=start_page),
        )

    def _build_next_url(self, next_page: int) -> str:
        """
        Build the URL for the next page. Subclasses must implement this.
        """
        raise NotImplementedError(f"{self.__class__.__name__} must implement _build_next_url()")

    def _create_pagination_request(
        self, current_page: int, total_pages: int
    ) -> scrapy.Request | None:
        """
        Create request for next page if one exists.
        """
        if current_page < total_pages:
            next_page = current_page + 1
            self.logger.debug(f"Fetching page {next_page}/{total_pages or '?'}")
            return scrapy.Request(
                url=self._build_next_url(next_page),
                callback=self.parse,
                meta=self.get_request_meta(page_no=next_page),
            )
        return None

    def _log_pagination_complete(self) -> None:
        """
        Log completion summary using total_pages and total_records.
        """
        self.logger.info(
            f"Completed scraping. Total pages: {self.total_pages}, "
            f"Total records: {self.total_records}"
        )
