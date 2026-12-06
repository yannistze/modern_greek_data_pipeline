"""Blake3 hashing pipelines for URL and content deduplication."""

from typing import Any

import scrapy
from itemadapter import ItemAdapter
from scrapy import Spider

from modern_greek_scraper.constants import (
    FIELD_CONTENT_HASH_HEX,
    FIELD_DOCUMENTS,
    FIELD_URL_HASH_HEX,
)
from modern_greek_scraper.pipelines.base import BasePipeline
from modern_greek_scraper.utils import compute_blake3_hash


class URLHashPipeline(BasePipeline):
    """Compute Blake3 hashes for document URLs (used for deduplication)."""

    def _process_document(self, doc: dict[str, Any], spider: Spider) -> bool:
        """
        Process document and add URL hash. Returns True if hash was computed.
        """
        # Hash the URL if present (for deduplication cache)
        url = doc.get("url")
        if not url or not isinstance(url, str):
            return False

        # Skip if URL hash already exists (idempotency)
        if doc.get(FIELD_URL_HASH_HEX):
            return False

        try:
            url_hash_hex = compute_blake3_hash(url)
            doc[FIELD_URL_HASH_HEX] = url_hash_hex
            spider.logger.debug(
                f"Computed URL hash for '{doc.get('field', 'unknown')}': {url_hash_hex[:16]}..."
            )
            self._inc_stat("pipeline/url_hash/url_hashes_computed")
            return True
        except Exception as e:
            spider.logger.error(
                f"URL hash computation failed for '{doc.get('field', 'unknown')}': {e}"
            )
            self._inc_stat("pipeline/url_hash/url_hash_failed")
            return False

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Process all documents and compute Blake3 hashes for URLs.
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS, [])

        if not isinstance(documents, list):
            spider.logger.debug("No documents found in item, skipping URL hash computation")
            self._inc_stat("pipeline/url_hash/items_skipped_no_documents")
            return item

        hashed_count = 0
        skipped_count = 0

        for doc in documents:
            if not isinstance(doc, dict):
                continue

            if self._process_document(doc, spider):
                hashed_count += 1
            else:
                skipped_count += 1

        adapter[FIELD_DOCUMENTS] = documents

        self._inc_stat("pipeline/url_hash/items_processed")
        if hashed_count > 0:
            spider.logger.info(
                f"Computed URL hashes for {hashed_count} documents ({skipped_count} skipped)"
            )

        return item


class ContentHashPipeline(BasePipeline):
    """Compute Blake3 hashes for document content (used for deduplication)."""

    def _process_document(self, doc: dict[str, Any], spider: Spider) -> bool:
        """
        Process document and add content hash. Returns True if hash was computed.
        """
        # Hash the content if present
        content = doc.get("content")
        if not content or not isinstance(content, str):
            return False

        # Skip if content hash already exists (idempotency)
        if doc.get(FIELD_CONTENT_HASH_HEX):
            return False

        try:
            hash_hex = compute_blake3_hash(content)
            doc[FIELD_CONTENT_HASH_HEX] = hash_hex
            spider.logger.debug(
                f"Computed content hash for '{doc.get('field', 'unknown')}': {hash_hex[:16]}..."
            )
            self._inc_stat("pipeline/content_hash/content_hashes_computed")
            return True
        except Exception as e:
            spider.logger.error(
                f"Content hash computation failed for '{doc.get('field', 'unknown')}': {e}"
            )
            self._inc_stat("pipeline/content_hash/content_hash_failed")
            return False

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Process all documents and compute Blake3 hashes for content.
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS, [])

        if not isinstance(documents, list):
            spider.logger.debug("No documents found in item, skipping content hash computation")
            self._inc_stat("pipeline/content_hash/items_skipped_no_documents")
            return item

        hashed_count = 0
        skipped_count = 0

        for doc in documents:
            if not isinstance(doc, dict):
                continue

            if self._process_document(doc, spider):
                hashed_count += 1
            else:
                skipped_count += 1

        adapter[FIELD_DOCUMENTS] = documents

        self._inc_stat("pipeline/content_hash/items_processed")
        if hashed_count > 0:
            spider.logger.info(
                f"Computed content hashes for {hashed_count} documents ({skipped_count} skipped)"
            )

        return item
