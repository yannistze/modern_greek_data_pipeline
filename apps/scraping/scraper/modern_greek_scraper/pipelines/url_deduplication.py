"""URL deduplication pipeline to skip re-downloading known files."""

from typing import Any

import scrapy
from itemadapter import ItemAdapter
from scrapy import Spider
from scrapy.exceptions import DropItem

from modern_greek_scraper.constants import (
    FIELD_DOCUMENTS,
    FIELD_RAW_DATA_IDX,
    FIELD_SKIP_DOWNLOAD,
    FIELD_SOURCE_URL,
    FIELD_URL_HASH_HEX,
)
from modern_greek_scraper.db.url_cache import FileURLCache
from modern_greek_scraper.pipelines.base import BasePipeline

__all__ = ["URLDeduplicationPipeline"]


class URLDeduplicationPipeline(BasePipeline):
    """
    Check URLs against cache to avoid re-downloading files.

    This pipeline runs BEFORE DocumentDownloadPipeline to prevent
    expensive downloads of files we've already processed.

    Supports optional TTL to refresh data after configured period.
    """

    @classmethod
    def _create_instance(cls, crawler: Any, *args, **kwargs) -> "URLDeduplicationPipeline":
        """
        Create pipeline instance from crawler settings.
        """
        # Get TTL setting (in days), None means no expiration
        ttl_days = crawler.settings.get("URL_CACHE_TTL_DAYS")
        if ttl_days is not None:
            ttl_days = int(ttl_days)

        pipeline = cls(ttl_days=ttl_days)
        return pipeline

    def __init__(self, ttl_days: int | None = None) -> None:
        """
        Initialize URL deduplication pipeline.

        Args:
            ttl_days: Optional TTL in days. If None, cached URLs never expire.
                     If set, URLs older than TTL will be re-downloaded.
        """
        super().__init__()
        self.ttl_days = ttl_days

    def _validate_url_hash(self, doc: dict[str, Any], url: str, spider: Spider) -> bytes | None:
        """
        Validate and return URL hash bytes, or None if missing.
        """
        url_hash_hex = doc.get(FIELD_URL_HASH_HEX)
        if not url_hash_hex:
            spider.logger.warning(
                f"URL hash not found for {url[:50]}... - "
                "ensure URLHashPipeline runs before URLDeduplicationPipeline"
            )
            self._inc_stat("pipeline/url_dedup/urls_missing_hash")
            return None

        return bytes.fromhex(url_hash_hex)

    async def _check_and_mark_cached_url(
        self, doc: dict[str, Any], url: str, url_hash_bytes: bytes, spider: Spider
    ) -> bool:
        """
        Check if URL is cached and mark for skipping if so. Returns True if cached.
        """
        is_cached = await FileURLCache.is_url_cached(url_hash_bytes, self.ttl_days)

        if is_cached:
            doc[FIELD_SKIP_DOWNLOAD] = True
            spider.logger.debug(
                f"URL in cache, skipping download: {url[:50]}... "
                f"(hash: {url_hash_bytes.hex()[:16]}..., TTL: {self.ttl_days} days)"
            )
            self._inc_stat("pipeline/url_dedup/urls_cached_skipped")
            return True

        self._inc_stat("pipeline/url_dedup/urls_new_will_download")
        return False

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Check document URLs against cache and mark for skipping if cached.
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS)

        if documents is None:
            self._inc_stat("pipeline/url_dedup/items_missing_documents")
            raw_data_idx = adapter.get(FIELD_RAW_DATA_IDX, "unknown")
            source_url = adapter.get(FIELD_SOURCE_URL, "unknown")
            raise DropItem(
                f"No '{FIELD_DOCUMENTS}' field found in item (raw_data_idx={raw_data_idx}, source={source_url}). "
                f"This pipeline requires DocumentExtractionPipeline to run first.",
                log_level="ERROR",
            )

        if not isinstance(documents, list):
            self._inc_stat("pipeline/url_dedup/documents_invalid_type")
            raise DropItem(
                f"'documents' must be list, got {type(documents).__name__}. "
                f"Check DocumentExtractionPipeline output.",
                log_level="ERROR",
            )

        total_urls = 0
        cached_urls = 0

        for doc in documents:
            if not isinstance(doc, dict):
                continue

            url = doc.get("url")
            if not url or not isinstance(url, str):
                continue

            total_urls += 1

            # Validate URL hash exists
            url_hash_bytes = self._validate_url_hash(doc, url, spider)
            if not url_hash_bytes:
                continue

            # Check cache and mark for skipping if cached
            if await self._check_and_mark_cached_url(doc, url, url_hash_bytes, spider):
                cached_urls += 1

        adapter[FIELD_DOCUMENTS] = documents

        self._inc_stat("pipeline/url_dedup/items_processed")
        self._inc_stat("pipeline/url_dedup/total_urls_checked", total_urls)

        if total_urls > 0:
            new_urls = total_urls - cached_urls
            spider.logger.info(
                f"URL deduplication: {cached_urls}/{total_urls} URLs cached "
                f"(will skip), {new_urls} new (will download)"
                + (f" [TTL: {self.ttl_days} days]" if self.ttl_days else " [no TTL]")
            )

        return item
