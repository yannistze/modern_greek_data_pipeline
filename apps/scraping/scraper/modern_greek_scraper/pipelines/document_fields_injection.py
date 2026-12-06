"""Document fields injection pipeline."""

from typing import Any

import scrapy
from itemadapter import ItemAdapter
from scrapy import Spider
from scrapy.exceptions import NotConfigured

from modern_greek_scraper.constants import FIELD_DOCUMENT_FIELDS
from modern_greek_scraper.pipelines.base import BasePipeline, ensure_item_field


class DocumentFieldsInjectionPipeline(BasePipeline):
    """Injects document_fields configuration from spider config into each item."""

    @classmethod
    def _create_instance(cls, crawler: Any, *args, **kwargs) -> "DocumentFieldsInjectionPipeline":
        """
        Create pipeline instance from spider_config.
        """
        spider_config = getattr(crawler.spider, "spider_config", None)
        if spider_config is None:
            raise NotConfigured("DocumentFieldsInjectionPipeline requires `spider_config`")

        document_fields = []
        if spider_config.document_fields:
            # Convert Pydantic models to dicts for processing
            document_fields = [field.model_dump() for field in spider_config.document_fields]

        if not document_fields:
            raise NotConfigured("No `document_fields` configured in `spider_config`")

        return cls(document_fields=document_fields)

    def __init__(self, document_fields: list[dict[str, Any]]) -> None:
        super().__init__()
        self.document_fields = document_fields

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Inject document_fields configuration into item.
        """
        adapter = ItemAdapter(item)

        # Check if item already has document fields (allows per-item overrides)
        if adapter.get(FIELD_DOCUMENT_FIELDS):
            spider.logger.debug(f"Item already has {FIELD_DOCUMENT_FIELDS}, skipping injection")
            self._inc_stat("pipeline/document_fields_injection/items_skipped_existing")
            return item

        ensure_item_field(item, FIELD_DOCUMENT_FIELDS)
        adapter[FIELD_DOCUMENT_FIELDS] = self.document_fields

        self._inc_stat("pipeline/document_fields_injection/items_processed")
        spider.logger.debug(
            f"Injected {len(self.document_fields)} document field configs into item"
        )

        return item
