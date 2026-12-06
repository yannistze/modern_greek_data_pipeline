"""Base spider with automatic YAML configuration loading.

Scrapy Execution Order:
1. update_settings() - Called when spider class is loaded (before instantiation)
2. __init__() - Called when spider instance is created
3. parse() and other instance methods - Called during crawling
"""

from datetime import datetime
from typing import Any

import scrapy

from modern_greek_scraper.config import ConfigManager
from modern_greek_scraper.constants import FIELD_PAGE_NO_RAW, FIELD_SOURCE_URL_RAW
from modern_greek_scraper.pipelines import ensure_item_field
from modern_greek_scraper.spiders.decorators import (
    handle_pagination_parse_errors,
    handle_parse_errors,
)

__all__ = ["BaseSpider", "handle_parse_errors", "handle_pagination_parse_errors"]


class BaseSpider(scrapy.Spider):
    """
    Base spider with automatic YAML configuration loading.

    All spiders should inherit from this to use centralized config management.
    Spider-specific settings are in config/config.yaml under 'spiders' section.

    Example:
        class MySpider(BaseSpider):
            name = "my_spider"
            # Settings loaded automatically from YAML

        # To enable Playwright:
        class MyPlaywrightSpider(BaseSpider):
            name = "my_playwright_spider"
            use_playwright = True

            custom_settings = {
                "DOWNLOAD_HANDLERS": {
                    "http": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
                    "https": "scrapy_playwright.handler.ScrapyPlaywrightDownloadHandler",
                },
            }
    """

    # Override this in subclasses to enable Playwright
    use_playwright: bool = False

    def __init__(self, *args, **kwargs):
        """
        Initialize spider and load configuration.
        """
        config_manager = ConfigManager.get_instance()
        config_manager.load()

        spider_config = config_manager.get_spider_config(self.name)

        # Validate spider configuration exists
        if spider_config is None:
            raise ValueError(
                f"No configuration found for spider '{self.name}'. "
                f"Please add spider settings to config.yaml under 'spider_custom_settings.{self.name}'"
            )

        # Store spider config for pipeline access
        self.spider_config = spider_config

        # Validate and set required configuration
        if spider_config.allowed_domains:
            self.allowed_domains = spider_config.allowed_domains
        else:
            self.logger.warning(f"Spider '{self.name}' has no allowed_domains configured")

        if spider_config.start_urls:
            self.start_urls = spider_config.start_urls
        elif not spider_config.base_url:
            raise ValueError(
                f"Spider '{self.name}' must have either 'start_urls' or 'base_url' configured"
            )

        if spider_config.base_url:
            self.base_url = spider_config.base_url

        # Store run date for consistency across multi-day runs
        self.run_date: str = datetime.now().strftime("%Y_%m_%d")

        super().__init__(*args, **kwargs)
        self.logger.info(f"Initializing spider: {self.name}")
        self.logger.debug(
            f"Spider configuration loaded: {len(self.allowed_domains or [])} domains, "
            f"{len(self.start_urls or [])} start URLs"
        )
        self.logger.debug(f"Spider run date: {self.run_date}")

    def get_request_meta(self, **extra_meta) -> dict:
        """
        Get request meta with Playwright enabled if configured.

        Args:
            **extra_meta: Additional meta fields to include

        Returns:
            Dictionary with meta fields including playwright flag if enabled

        Example:
            meta = self.get_request_meta(page_no=1, custom_field="value")
        """
        meta = extra_meta.copy()
        if self.use_playwright:
            meta["playwright"] = True
        return meta

    def add_source_metadata(self, item: scrapy.Item, response) -> scrapy.Item:
        """
        Add source URL and pagination metadata to item.

        This metadata is extracted by RawDataNestingPipeline and stored at top level.

        Args:
            item: The item to add metadata to
            response: The response object containing URL and meta

        Returns:
            The item with metadata added

        Example:
            item = SchemaInferredItem.from_dict(data)
            item = self.add_source_metadata(item, response)
            yield item
        """
        # Add source URL
        ensure_item_field(item, FIELD_SOURCE_URL_RAW)
        item[FIELD_SOURCE_URL_RAW] = response.url

        # Add pagination info if available
        if "page_no" in response.meta:
            ensure_item_field(item, FIELD_PAGE_NO_RAW)
            item[FIELD_PAGE_NO_RAW] = response.meta["page_no"]

        return item

    @classmethod
    def update_settings(cls, settings: Any) -> None:
        """
        Update spider settings from YAML configuration.

        Called first by Scrapy when loading spider class, before instantiation.
        Merges class-level custom_settings with YAML settings.

        Special handling for ITEM_PIPELINES to merge instead of replace.
        """
        config_manager = ConfigManager.get_instance()
        config_manager.load()

        if getattr(cls, "use_playwright", False):
            # Enable Playwright download handlers
            playwright_handlers = {
                "DOWNLOAD_HANDLERS": {
                    "http": "modern_greek_scraper.download_handlers.PlaywrightFileDownloadHandler",
                    "https": "modern_greek_scraper.download_handlers.PlaywrightFileDownloadHandler",
                },
                "PLAYWRIGHT_BROWSER_RECYCLE_ENABLED": True,
            }
            settings.update(playwright_handlers)

            # Enable scrapy-playwright memory extension
            # Replaces default Scrapy memory extension to include browser process memory
            existing_extensions = settings.getdict("EXTENSIONS") or {}
            merged_extensions = {
                **existing_extensions,
                "scrapy.extensions.memusage.MemoryUsage": None,
                "scrapy_playwright.memusage.ScrapyPlaywrightMemoryUsageExtension": 0,
            }
            settings.set("EXTENSIONS", merged_extensions)

        if hasattr(cls, "custom_settings") and cls.custom_settings:
            # Handle ITEM_PIPELINES specially - merge instead of replace
            if "ITEM_PIPELINES" in cls.custom_settings:
                existing_pipelines = settings.getdict("ITEM_PIPELINES")
                custom_pipelines = cls.custom_settings["ITEM_PIPELINES"]
                merged_pipelines = {**existing_pipelines, **custom_pipelines}

                # Update custom_settings with merged pipelines
                custom_settings_copy = cls.custom_settings.copy()
                custom_settings_copy["ITEM_PIPELINES"] = merged_pipelines
                settings.update(custom_settings_copy)
            else:
                settings.update(cls.custom_settings)

        spider_settings = config_manager.get_spider_settings(cls.name)
        settings.update(spider_settings)

        paths = config_manager.paths
        output_dir = paths.get_output_dir(cls.name)  # {base}/{spider_name}
        settings.set("OUTPUT_DIR", output_dir)
        settings.set("FILES_STORE", output_dir)
