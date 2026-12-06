"""Document download pipeline using Playwright for protected content."""

from pathlib import Path
from typing import Any

import scrapy
from itemadapter import ItemAdapter
from scrapy.pipelines.files import FilesPipeline

from modern_greek_scraper.constants import (
    FIELD_DOCUMENTS,
    FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES,
    FIELD_SKIP_DOWNLOAD,
)
from modern_greek_scraper.pipelines.base import PipelinePathManager, StatsTrackingMixin
from modern_greek_scraper.utils import compute_blake3_hash


class DocumentDownloadPipeline(FilesPipeline, StatsTrackingMixin):
    """
    File download pipeline using Playwright for protected content.

    Downloads files from the 'documents' field and updates each document
    with the local file path.
    """

    @classmethod
    def from_crawler(cls, crawler: Any, *args, **kwargs) -> "DocumentDownloadPipeline":
        """
        Create pipeline from crawler with stats collector.
        """
        pipeline = super().from_crawler(crawler, *args, **kwargs)
        pipeline.stats = crawler.stats
        return pipeline

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stats = None

    @staticmethod
    def _normalize_url(url: str) -> str:
        """
        Convert http:// URLs to https://.
        """
        return url.replace("http://", "https://", 1) if url.startswith("http://") else url

    def get_media_requests(self, item: scrapy.Item, info: Any) -> list[scrapy.Request]:
        """
        Generate download requests from documents with 'url' field.

        Skips downloads for URLs marked with '_skip_download' flag (set by URLDeduplicationPipeline).
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS)

        if documents is None:
            info.spider.logger.error("Missing 'documents' field")
            self._inc_stat("pipeline/document_files/items_missing_documents")
            return []

        if not isinstance(documents, list):
            info.spider.logger.error(f"'documents' must be list, got {type(documents).__name__}")
            self._inc_stat("pipeline/document_files/documents_invalid_type")
            return []

        requests = []
        skipped_count = 0
        use_playwright = getattr(info.spider, "use_playwright", False)

        for idx, doc in enumerate(documents):
            if not isinstance(doc, dict):
                continue

            # Only process documents with 'url' field (skip 'content' fields)
            doc_url = doc.get("url")
            if not isinstance(doc_url, str):
                continue

            # Skip if marked for skipping by URLDeduplicationPipeline
            if doc.get(FIELD_SKIP_DOWNLOAD):
                skipped_count += 1
                info.spider.logger.debug(f"Skipping download for cached URL: {doc_url[:50]}...")
                self._inc_stat("pipeline/document_files/downloads_skipped_cached")
                continue

            url = self._normalize_url(doc_url)
            file_type = doc.get("file_type", "unknown")
            field = doc.get("field", "unknown")

            # Apply per-item field name overrides (e.g. {url: ECDC_txt_gz})
            field_name_overrides = adapter.get(FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES) or {}
            original_field = field
            field = field_name_overrides.get(field, field)
            if field != original_field:
                info.spider.logger.debug(f"Field name overridden: '{original_field}' → '{field}'")

            meta = {
                "document_index": idx,
                "file_type": file_type,
                "field": field,
            }
            if use_playwright:
                meta["playwright"] = True
                meta["playwright_file_download"] = True

            requests.append(
                scrapy.Request(
                    url=url,
                    headers={"Accept": "application/pdf,application/octet-stream,*/*"},
                    meta=meta,
                    dont_filter=True,
                )
            )

        self._inc_stat("pipeline/document_files/download_requests_created", len(requests))

        if skipped_count > 0:
            info.spider.logger.debug(
                f"Skipped {skipped_count} cached URLs, created {len(requests)} download requests"
            )

        return requests

    def file_path(self, request, response=None, info=None, *, item=None):
        """
        Generate file path: {FILES_STORE}/raw/{date}/files/{field}/{filename}.
        """
        field = request.meta.get("field", "unknown")

        filename = request.url.split("/")[-1].split("?")[0]

        # Hash filenames that exceed the 255-byte filesystem limit
        if filename and len(filename.encode()) > 200:
            ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""
            filename = compute_blake3_hash(request.url)[:16] + ext

        if not filename:
            filename = compute_blake3_hash(request.url)[:16]
            if response and hasattr(response, "headers"):
                content_type_header = response.headers.get("Content-Type")
                if content_type_header:
                    content_type = (
                        content_type_header.decode().lower()
                        if isinstance(content_type_header, bytes)
                        else str(content_type_header).lower()
                    )
                    # Map content type markers to file extensions
                    content_type_mappings = [
                        (["pdf"], ".pdf"),
                        (["word", "msword"], ".docx"),
                        (["csv", "comma-separated"], ".csv"),
                        (["text/plain"], ".txt"),
                        (["excel", "spreadsheet"], ".xlsx"),
                        (["json"], ".json"),
                        (["xml"], ".xml"),
                        (["gzip", "x-gzip"], ".gz"),
                    ]
                    for markers, extension in content_type_mappings:
                        if any(marker in content_type for marker in markers):
                            filename += extension
                            break

        return PipelinePathManager.build_document_file_path(field, filename, info.spider.run_date)

    def item_completed(self, results, item, info):
        """
        Update documents with absolute local file paths after downloads complete.
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS, [])

        files_store = Path(info.spider.settings.get("FILES_STORE", ""))

        url_to_idx = {
            self._normalize_url(doc.get("url", "")): idx
            for idx, doc in enumerate(documents)
            if isinstance(doc, dict) and doc.get("url")
        }

        successful_downloads = 0
        failed_downloads = 0

        for ok, file_info in results:
            if not ok:
                failed_downloads += 1
                continue

            if not isinstance(file_info, dict):
                continue

            successful_downloads += 1

            file_url = file_info.get("url", "")
            idx = url_to_idx.get(file_url)
            if idx is not None:
                documents[idx]["local_path"] = str(files_store / file_info["path"])

        adapter[FIELD_DOCUMENTS] = documents

        self._inc_stat("pipeline/document_files/items_processed")
        self._inc_stat("pipeline/document_files/files_downloaded_success", successful_downloads)
        self._inc_stat("pipeline/document_files/files_downloaded_failed", failed_downloads)

        return item
