"""Document storage and statistics pipelines."""

from contextlib import suppress
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import orjson
import scrapy
from itemadapter import ItemAdapter
from scrapy import Spider
from scrapy.exceptions import CloseSpider, DropItem, NotConfigured

from modern_greek_scraper.constants import (
    DIR_PROCESSED,
    DIR_RAW,
    FIELD_CONTENT_HASH_HEX,
    FIELD_DOCUMENTS,
    FIELD_DOMAIN,
    FIELD_PAGE_NO,
    FIELD_RAW_DATA,
    FIELD_RAW_DATA_IDX,
    FIELD_SCHEMA,
    FIELD_SKIP_DOWNLOAD,
    FIELD_SOURCE_URL,
    FIELD_URL_HASH_HEX,
)
from modern_greek_scraper.db.connection import DatabaseManager
from modern_greek_scraper.db.document_store import DocumentStore
from modern_greek_scraper.db.url_cache import FileURLCache
from modern_greek_scraper.pipelines.base import BasePipeline, PipelinePathManager
from modern_greek_scraper.utils.rotating_writer import ZstdRotatingWriter


class DocumentStoragePipeline(BasePipeline):
    """Save raw_data and processed documents to zstd-compressed rotated JSONL files."""

    @classmethod
    def _create_instance(cls, crawler: Any, *args, **kwargs) -> "DocumentStoragePipeline":
        """
        Create pipeline instance from crawler settings.
        """
        output_dir = crawler.settings.get("OUTPUT_DIR")
        if not output_dir:
            raise NotConfigured("OUTPUT_DIR setting is required but not configured")

        rotate_threshold = crawler.settings.get("STORAGE_ROTATE_THRESHOLD_BYTES")
        if rotate_threshold is None:
            raise NotConfigured(
                "STORAGE_ROTATE_THRESHOLD_BYTES setting is required but not configured"
            )

        zstd_compression_level = crawler.settings.get("STORAGE_ZSTD_COMPRESSION_LEVEL")
        if zstd_compression_level is None:
            raise NotConfigured(
                "STORAGE_ZSTD_COMPRESSION_LEVEL setting is required but not configured"
            )

        pipeline = cls()
        pipeline.output_dir = output_dir
        pipeline.rotate_threshold = int(rotate_threshold)
        pipeline.zstd_compression_level = int(zstd_compression_level)
        return pipeline

    def __init__(self) -> None:
        super().__init__()
        self.output_dir: str
        self.rotate_threshold: int
        self.zstd_compression_level: int
        self.raw_writers: dict[str, ZstdRotatingWriter] = {}
        self.processed_writers: dict[str, ZstdRotatingWriter] = {}
        self.file_uuid: dict[str, str] = {}
        self.documents_written: dict[str, int] = {}
        self.documents_inserted_db: dict[str, int] = {}
        self.documents_skipped_duplicate: dict[str, int] = {}
        self.raw_entries_written: dict[str, int] = {}
        self._instance_id = id(self)  # Track instance identity

    def open_spider(self, spider: Spider) -> None:
        """
        Open rotating zstd writers for raw and processed data.

        Note: Database initialization is handled automatically by BasePipeline via signals.
        """
        spider.logger.debug(
            f"DocumentStoragePipeline.open_spider() called for spider: {spider.name} "
            f"(instance: {self._instance_id})"
        )

        file_uuid = str(uuid4())
        self.file_uuid[spider.name] = file_uuid
        spider.logger.debug(
            f"Set file_uuid[{spider.name}] = {file_uuid} (instance: {self._instance_id})"
        )

        self.raw_writers[spider.name] = ZstdRotatingWriter(
            output_dir=self.output_dir,
            file_uuid=file_uuid,
            file_type=DIR_RAW,
            run_date=spider.run_date,
            rotate_threshold=self.rotate_threshold,
            compression_level=self.zstd_compression_level,
        )
        self.processed_writers[spider.name] = ZstdRotatingWriter(
            output_dir=self.output_dir,
            file_uuid=file_uuid,
            file_type=DIR_PROCESSED,
            run_date=spider.run_date,
            rotate_threshold=self.rotate_threshold,
            compression_level=self.zstd_compression_level,
        )

        self.raw_entries_written[spider.name] = 0
        self.documents_written[spider.name] = 0
        self.documents_inserted_db[spider.name] = 0
        self.documents_skipped_duplicate[spider.name] = 0

        threshold_gb = self.rotate_threshold / (1024**3)
        spider.logger.info(
            f"Writing raw data to {self.raw_writers[spider.name].current_path} "
            f"(zstd level {self.zstd_compression_level}, rotating at {threshold_gb:.1f} GiB)"
        )
        spider.logger.info(
            f"Writing processed documents to {self.processed_writers[spider.name].current_path} "
            f"(zstd level {self.zstd_compression_level}, rotating at {threshold_gb:.1f} GiB)"
        )

    def close_spider(self, spider: Spider) -> None:
        """
        Close writers, set stats metadata, and write sentinel file.

        Note: Database cleanup is handled automatically by BasePipeline via signals.
        """
        spider.logger.debug(
            f"DocumentStoragePipeline.close_spider() called for spider: {spider.name} "
            f"(instance: {self._instance_id})"
        )
        spider.logger.debug(f"file_uuid dict contents: {self.file_uuid}")

        # Get file UUID
        file_uuid = self.file_uuid.get(spider.name)
        if not file_uuid:
            spider.logger.error(
                f"No file UUID found for spider {spider.name} (instance: {self._instance_id}). "
                f"file_uuid dict: {self.file_uuid}"
            )
            raise CloseSpider(f"No file UUID found for spider {spider.name}")

        # Check if any documents were actually written (not all deduplicated)
        documents_written = self.documents_written.get(spider.name, 0)

        # Set stats for all counters in a loop
        stats_mapping = {
            "raw_entries_written": self.raw_entries_written,
            "documents_written": self.documents_written,
            "documents_inserted_db": self.documents_inserted_db,
            "documents_skipped_duplicate": self.documents_skipped_duplicate,
        }
        for stat_name, counter_dict in stats_mapping.items():
            if spider.name in counter_dict:
                self._set_stat(f"pipeline/document_storage/{stat_name}", counter_dict[spider.name])

        raw_writer = self.raw_writers[spider.name]
        processed_writer = self.processed_writers[spider.name]

        # Close writers (flushes and finalises zstd frames)
        raw_writer.close()
        processed_writer.close()

        # Delete all processed part files if all documents were deduplicated
        if documents_written == 0:
            spider.logger.info(
                f"No documents written for {spider.name} - "
                f"all documents were deduplicated. Deleting empty processed files."
            )
            self._delete_empty_processed_files(spider, processed_writer)
            self._inc_stat("pipeline/document_storage/empty_files_deleted")

        self._set_stat("pipeline/document_storage/raw_parts_written", len(raw_writer.all_parts))
        self._set_stat(
            "pipeline/document_storage/processed_parts_written", len(processed_writer.all_parts)
        )

        # Always write sentinel file for tracking (even if no data)
        self._write_sentinel_file(spider, file_uuid, raw_writer, processed_writer)

    def _delete_empty_processed_files(
        self, spider: Spider, processed_writer: ZstdRotatingWriter
    ) -> None:
        """
        Delete all processed part files when all documents were deduplicated.
        """
        for path in list(processed_writer.all_parts):
            if path.exists():
                try:
                    path.unlink()
                    spider.logger.info(f"Deleted empty processed file: {path}")
                except Exception as e:
                    spider.logger.error(f"Failed to delete empty processed file {path}: {e}")

    def _write_sentinel_file(
        self,
        spider: Spider,
        file_uuid: str,
        raw_writer: ZstdRotatingWriter,
        processed_writer: ZstdRotatingWriter,
    ) -> None:
        """
        Write sentinel file with statistics and part file listings from all pipelines.
        """
        output_dir = spider.settings.get("OUTPUT_DIR")
        if not output_dir:
            spider.logger.error("OUTPUT_DIR setting not configured, cannot write sentinel file")
            return

        sentinel_path = PipelinePathManager.get_sentinel_file_path(
            output_dir, file_uuid, spider.run_date
        )

        data_root = PipelinePathManager.get_data_root(output_dir)

        stats_dict = {
            "spider_name": spider.name,
            "crawl_completed_at": datetime.now(UTC).isoformat(),
            "output_dir": output_dir,
            "files": {
                "file_uuid": file_uuid,
                "raw_parts": raw_writer.all_relative_paths(data_root),
                "processed_parts": processed_writer.all_relative_paths(data_root),
            },
        }

        if self.stats:
            stats_dict["stats"] = dict(self.stats.get_stats())

        try:
            PipelinePathManager.ensure_path_exists(sentinel_path.parent)
            with open(sentinel_path, "w", encoding="utf-8") as f:
                json_content = orjson.dumps(
                    stats_dict, option=orjson.OPT_INDENT_2 | orjson.OPT_APPEND_NEWLINE
                ).decode("utf-8")
                f.write(json_content)

            spider.logger.info(f"Wrote sentinel file: {sentinel_path}")
        except Exception as e:
            spider.logger.error(f"Failed to write sentinel file: {e}")
            raise

    def _append_raw_data(self, raw_data: dict[str, Any], raw_data_idx: str, spider: Spider) -> None:
        """
        Append raw_data entry to the current raw part file.
        """
        raw_entry = {FIELD_RAW_DATA_IDX: raw_data_idx, FIELD_RAW_DATA: raw_data}

        self.raw_writers[spider.name].write(
            orjson.dumps(raw_entry, option=orjson.OPT_APPEND_NEWLINE).decode("utf-8")
        )

        if spider.name in self.raw_entries_written:
            self.raw_entries_written[spider.name] += 1

        spider.logger.debug(f"Wrote raw_data ID {raw_data_idx}")

    def _append_processed_data(self, processed_doc: dict[str, Any], spider: Spider) -> None:
        """
        Append processed document to the current processed part file.
        """
        # Create a copy without internal bytes field for JSON serialization
        doc_for_json = {k: v for k, v in processed_doc.items() if not k.startswith("_")}

        self.processed_writers[spider.name].write(
            orjson.dumps(doc_for_json, option=orjson.OPT_APPEND_NEWLINE).decode("utf-8")
        )

        document_hash = processed_doc.get("document_hash_hex", "unknown")
        spider.logger.debug(f"Wrote processed document hash {document_hash}")

    def _validate_item_data(
        self, adapter: ItemAdapter, spider: Spider
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        """
        Validate item has required data, return (raw_data_idx, raw_data, documents).
        """
        # Validate required fields
        for field in (FIELD_RAW_DATA_IDX, FIELD_RAW_DATA):
            if not adapter.get(field):
                raise DropItem(f"Missing '{field}' (should be added by RawDataNestingPipeline)")

        # Validate documents field type
        documents = adapter.get(FIELD_DOCUMENTS, [])
        if not isinstance(documents, list):
            raise DropItem(f"'documents' must be list, got {type(documents).__name__}")

        return adapter[FIELD_RAW_DATA_IDX], adapter[FIELD_RAW_DATA], documents

    def _create_processed_document(
        self,
        doc: dict[str, Any],
        source_url: str | None,
        domain: str | None,
        page_no: int | None,
        schema: dict[str, Any],
        raw_data_idx: str,
    ) -> dict[str, Any]:
        """
        Create processed document entry with content and metadata.

        Includes document content and all relevant metadata.
        """
        metadata = {
            FIELD_RAW_DATA_IDX: raw_data_idx,
            FIELD_SCHEMA: schema,
            "field": doc.get("field"),
            "file_type": doc.get("file_type"),
        }

        if page_no is not None:
            metadata["page_no"] = page_no
        if "url" in doc:
            metadata["file_url"] = doc["url"]
        if "local_path" in doc:
            metadata["file_local_path"] = doc["local_path"]

        content_hash_hex = doc.get(FIELD_CONTENT_HASH_HEX)
        content_hash_bytes = None
        if content_hash_hex:
            with suppress(ValueError):
                content_hash_bytes = bytes.fromhex(content_hash_hex)

        processed = {
            "url": source_url,
            "domain": domain,
            "document_field": doc.get("field"),
            "document_hash_hex": content_hash_hex,
            "content": doc.get("content"),
            "metadata": metadata,
            "created_at": datetime.now(UTC).isoformat(),
        }

        # Store bytes separately - not serialized to JSON, only used for DB
        if content_hash_bytes is not None:
            processed["_document_hash_bytes"] = content_hash_bytes

        return processed

    async def _is_duplicate(self, doc: dict[str, Any], spider: Spider) -> bool:
        """
        Check if document is a duplicate based on content hash.
        """
        document_hash_hex = doc.get(FIELD_CONTENT_HASH_HEX)
        if not document_hash_hex:
            return False

        hash_bytes = bytes.fromhex(document_hash_hex)
        if await DocumentStore.hash_exists(hash_bytes):
            spider.logger.debug(f"Skipping duplicate hash {document_hash_hex}")
            return True
        return False

    async def _save_document(
        self,
        processed_doc: dict[str, Any],
        raw_file_path: str,
        processed_file_path: str,
        spider: Spider,
    ) -> bool:
        """
        Save document to DB and file, return success status.

        Insert and update_paths run in a single transaction on one connection,
        reducing DB round-trips from 3 pool acquires + 3 WAL flushes to 1 + 1.
        If the file write fails, the transaction rolls back automatically.
        """
        document_hash = processed_doc.get("_document_hash_bytes")
        url = processed_doc.get("url")
        domain = processed_doc.get("domain")
        document_field = processed_doc.get("document_field")
        metadata = processed_doc.get("metadata", {})

        document_id = None
        try:
            async with DatabaseManager.acquire() as conn, conn.transaction():
                # Insert
                try:
                    document_id = await DocumentStore.insert_with_conn(
                        conn,
                        url=url,
                        domain=domain,
                        spider_name=spider.name,
                        document_field=document_field,
                        document_hash=document_hash,
                        metadata=metadata,
                    )
                    if document_id is None:
                        raise RuntimeError("Insert returned None")
                except Exception as e:
                    spider.logger.error(f"DB insert failed: {e}, skipping document")
                    self._inc_stat("pipeline/document_storage/documents_db_insert_failed")
                    return False

                # Write to file — if this raises, transaction rolls back automatically
                try:
                    self._append_processed_data(processed_doc, spider)
                except Exception as e:
                    spider.logger.error(f"File write failed: {e}, rolling back DB record")
                    self._inc_stat("pipeline/document_storage/documents_file_write_failed")
                    raise

                # Re-read path after write in case rotation happened
                data_root = PipelinePathManager.get_data_root(self.output_dir)
                current_processed_path = self.processed_writers[spider.name].relative_path(
                    data_root
                )

                # Update paths
                try:
                    await DocumentStore.update_paths_with_conn(
                        conn, document_id, raw_file_path, current_processed_path
                    )
                except Exception as e:
                    spider.logger.error(f"Path update failed for ID {document_id}: {e}")
                    self._inc_stat("pipeline/document_storage/documents_path_update_failed")
                    raise

        except Exception:
            return False

        return True

    def _save_raw_data(self, raw_data: dict[str, Any], raw_data_idx: str, spider: Spider) -> None:
        """
        Save raw data to file and update stats.
        """
        try:
            self._append_raw_data(raw_data, raw_data_idx, spider)
            self._inc_stat("pipeline/document_storage/raw_entries_saved")
        except Exception as e:
            spider.logger.error(f"Failed to append raw_data: {e}")
            self._inc_stat("pipeline/document_storage/raw_entries_failed")
            raise

    def _update_counters(self, spider: Spider, processed_count: int, skipped_count: int) -> None:
        """
        Update all document counters and stats.
        """
        for counter_dict in [self.documents_written, self.documents_inserted_db]:
            if spider.name in counter_dict:
                counter_dict[spider.name] += processed_count

        if spider.name in self.documents_skipped_duplicate:
            self.documents_skipped_duplicate[spider.name] += skipped_count

        self._inc_stat("pipeline/document_storage/items_processed")
        self._inc_stat("pipeline/document_storage/documents_processed", processed_count)
        self._inc_stat("pipeline/document_storage/documents_inserted_db", processed_count)
        self._inc_stat("pipeline/document_storage/documents_skipped_duplicate", skipped_count)

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Save raw_data and processed documents.
        """
        adapter = ItemAdapter(item)
        raw_data_idx, raw_data, documents = self._validate_item_data(adapter, spider)

        source_url = adapter.get(FIELD_SOURCE_URL)
        domain = adapter.get(FIELD_DOMAIN)
        page_no = adapter.get(FIELD_PAGE_NO)
        schema = adapter.get(FIELD_SCHEMA, {})

        if spider.name not in self.raw_writers:
            raise RuntimeError(f"Raw writer not opened for {spider.name}")

        # Save raw data
        self._save_raw_data(raw_data, raw_data_idx, spider)

        # Get current raw file path for DB records
        data_root = PipelinePathManager.get_data_root(self.output_dir)
        raw_file_path = self.raw_writers[spider.name].relative_path(data_root)

        # Process each document
        processed_count = 0
        skipped_count = 0
        url_cache_updates = 0

        for doc in documents:
            if not isinstance(doc, dict):
                continue

            # Skip documents marked for download skip (URL deduplication)
            if doc.get(FIELD_SKIP_DOWNLOAD):
                skipped_count += 1
                self._inc_stat("pipeline/document_storage/documents_skipped_url_cached")
                continue

            # Skip documents without content hash (empty/unparsable content)
            content_hash = doc.get(FIELD_CONTENT_HASH_HEX)
            if not content_hash:
                skipped_count += 1
                spider.logger.warning(
                    f"Skipping document without content hash for field '{doc.get('field', 'unknown')}' - "
                    f"content may be empty or unparsable"
                )
                self._inc_stat("pipeline/document_storage/documents_skipped_no_content_hash")
                continue

            # Skip duplicates
            if await self._is_duplicate(doc, spider):
                skipped_count += 1
                continue

            # Create and save document
            processed_doc = self._create_processed_document(
                doc, source_url, domain, page_no, schema, raw_data_idx
            )

            # Snapshot processed path before write (rotation may change it mid-loop)
            processed_file_path = self.processed_writers[spider.name].relative_path(data_root)

            if await self._save_document(processed_doc, raw_file_path, processed_file_path, spider):
                processed_count += 1

                # Add URL to cache after successful save (only for URL-based documents)
                url = doc.get("url")
                url_hash_hex = doc.get(FIELD_URL_HASH_HEX)
                if url and url_hash_hex:
                    try:
                        url_hash_bytes = bytes.fromhex(url_hash_hex)
                        if await FileURLCache.add_url(url_hash_bytes, url, spider.name):
                            url_cache_updates += 1
                            self._inc_stat("pipeline/document_storage/url_cache_updates")
                    except Exception as e:
                        spider.logger.warning(f"Failed to update URL cache for {url[:50]}...: {e}")
                        self._inc_stat("pipeline/document_storage/url_cache_updates_failed")

        # Update counters and stats
        self._update_counters(spider, processed_count, skipped_count)

        spider.logger.debug(
            f"Saved 1 raw_data entry + {processed_count} documents ({skipped_count} duplicates skipped)"
            + (f", {url_cache_updates} URL cache updates" if url_cache_updates > 0 else "")
        )

        return item
