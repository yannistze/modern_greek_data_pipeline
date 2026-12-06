"""Data processing pipelines for validation, logging, nesting, and schema extraction."""

import json
from uuid import uuid4

import scrapy
from genson import SchemaBuilder
from itemadapter import ItemAdapter
from scrapy import Spider
from scrapy.exceptions import DropItem

from modern_greek_scraper.constants import (
    FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES,
    FIELD_PAGE_NO,
    FIELD_PAGE_NO_RAW,
    FIELD_RAW_DATA,
    FIELD_RAW_DATA_IDX,
    FIELD_SCHEMA,
    FIELD_SOURCE_URL,
    FIELD_SOURCE_URL_RAW,
    FIELD_SPIDER_NAME,
)
from modern_greek_scraper.pipelines.base import BasePipeline, ensure_item_field


class RawDataNestingPipeline(BasePipeline):
    """Nests the entire item under a 'raw_data' field and adds source metadata and UUID."""

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Nest item data under raw_data and add metadata.
        """
        adapter = ItemAdapter(item)

        # Extract metadata fields before clearing
        source_url = adapter.get(FIELD_SOURCE_URL_RAW)
        if source_url is None:
            self._inc_stat("pipeline/raw_data_nesting/items_missing_source_url")
            available_fields = list(adapter.keys())
            raise DropItem(
                f"Missing required field '{FIELD_SOURCE_URL_RAW}'. "
                f"Available fields: {available_fields}. "
                f"Ensure spider calls add_source_metadata() before yielding items.",
                log_level="WARNING",
            )

        page_no = adapter.get(FIELD_PAGE_NO_RAW)
        download_field_name_overrides = adapter.get(FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES)
        raw_data_idx = str(uuid4())

        # Get item data and remove transport fields before nesting
        item_dict = dict(adapter.asdict())
        item_dict.pop(FIELD_SOURCE_URL_RAW, None)
        item_dict.pop(FIELD_PAGE_NO_RAW, None)
        item_dict.pop(FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES, None)

        # Clear and rebuild item
        item.clear()
        ensure_item_field(
            item,
            [
                FIELD_RAW_DATA_IDX,
                FIELD_SOURCE_URL,
                FIELD_SPIDER_NAME,
                FIELD_PAGE_NO,
                FIELD_RAW_DATA,
                FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES,
            ],
        )

        adapter[FIELD_RAW_DATA_IDX] = raw_data_idx
        adapter[FIELD_SOURCE_URL] = source_url
        adapter[FIELD_SPIDER_NAME] = spider.name
        adapter[FIELD_PAGE_NO] = page_no
        adapter[FIELD_RAW_DATA] = item_dict
        adapter[FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES] = download_field_name_overrides

        self._inc_stat("pipeline/raw_data_nesting/items_processed")
        return item


class SchemaExtractionPipeline(BasePipeline):
    """Extracts JSON Schema from raw_data and stores it in a 'schema' field."""

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Extract JSON Schema from raw_data.
        """
        adapter = ItemAdapter(item)

        raw_data = adapter.get(FIELD_RAW_DATA)
        if not raw_data:
            self._inc_stat("pipeline/schema_extraction/items_dropped")
            raw_data_idx = adapter.get(FIELD_RAW_DATA_IDX, "unknown")
            source_url = adapter.get(FIELD_SOURCE_URL, "unknown")
            raise DropItem(
                f"No '{FIELD_RAW_DATA}' found in item (raw_data_idx={raw_data_idx}, source={source_url}). "
                f"This indicates RawDataNestingPipeline may have failed.",
                log_level="WARNING",
            )

        builder = SchemaBuilder()
        builder.add_object(raw_data)
        schema = builder.to_schema()

        ensure_item_field(item, FIELD_SCHEMA)
        adapter[FIELD_SCHEMA] = schema.get("properties", {})

        self._inc_stat("pipeline/schema_extraction/items_processed")
        return item


class ValidationPipeline(BasePipeline):
    """Validates items before processing."""

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Validate item is not empty.
        """
        adapter = ItemAdapter(item)

        if not adapter:
            self._inc_stat("pipeline/validation/items_dropped")
            raise DropItem(
                f"Empty item received from spider '{spider.name}'. "
                f"Check spider parse method to ensure items are yielded correctly."
            )

        self._inc_stat("pipeline/validation/items_validated")
        return item


class LoggingPipeline(BasePipeline):
    """Logs processed items at debug level."""

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Log item data.
        """
        adapter = ItemAdapter(item)

        spider.logger.debug(
            f"Processing item:\n{json.dumps(adapter.asdict(), indent=2, ensure_ascii=False)}\n"
        )

        self._inc_stat("pipeline/logging/items_logged")
        return item
