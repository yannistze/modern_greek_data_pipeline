"""Document extraction pipeline."""

from typing import Any

import scrapy
from glom import PathAccessError, glom
from itemadapter import ItemAdapter
from scrapy import Spider
from scrapy.exceptions import DropItem

from modern_greek_scraper.constants import (
    FIELD_DOCUMENT_FIELDS,
    FIELD_DOCUMENTS,
    FIELD_RAW_DATA,
    FIELD_SOURCE_URL,
)
from modern_greek_scraper.pipelines.base import BasePipeline, ensure_item_field


class DocumentExtractionPipeline(BasePipeline):
    """Extracts multiple document fields from raw_data into a 'documents' list."""

    def __init__(self) -> None:
        super().__init__()

    # Field extraction helpers

    def _safe_glom(self, data: Any, path: str, spider: Spider) -> Any | None:
        """
        Extract value using glom, return None if path not found.
        """
        try:
            return glom(data, path)
        except PathAccessError as e:
            spider.logger.warning(f"Path not found, skipping: {e}")
            return None

    def _is_url(self, content: Any) -> bool:
        """
        Check if content is a URL string.
        """
        return isinstance(content, str) and content.startswith(("http://", "https://"))

    def _create_document(self, field: str, file_type: str | None, content: Any) -> dict[str, Any]:
        """
        Create document dict with 'url' for URLs, 'content' otherwise.
        """
        if self._is_url(content):
            return {"field": field, "file_type": file_type, "url": content}
        return {"field": field, "file_type": file_type, "content": content}

    def _process_list_field(
        self,
        field_name: str,
        field_value: Any,
        list_field: str | None,
        file_type: str | None,
        spider: Spider,
    ) -> list[dict[str, Any]]:
        """
        Process list-type field and return document entries.
        """
        if not isinstance(field_value, list):
            spider.logger.error(
                f"Field '{field_name}' configured as list but got {type(field_value).__name__}"
            )
            self._inc_stat("pipeline/document_extraction/list_type_mismatch")
            return []

        documents = []
        for idx, item_value in enumerate(field_value):
            # Extract content from list item (inline _extract_list_item_content)
            content = (
                item_value if not list_field else self._safe_glom(item_value, list_field, spider)
            )
            if content is None:
                continue

            # Build field name for list items (inline _build_list_field_name)
            doc_field = f"{field_name}.{idx}.{list_field}" if list_field else f"{field_name}.{idx}"
            documents.append(self._create_document(doc_field, file_type, content))

        return documents

    def _process_single_field(
        self, field_name: str, field_value: Any, file_type: str | None
    ) -> list[dict[str, Any]]:
        """
        Process single-type field and return document entry.
        """
        return [self._create_document(field_name, file_type, field_value)]

    def _process_field_config(
        self, field_config: dict[str, Any], raw_data: dict[str, Any], spider: Spider
    ) -> list[dict[str, Any]]:
        """
        Process field configuration and return extracted documents.
        """
        field_name = field_config.get("field")
        field_type = field_config.get("field_type", "single")
        list_field = field_config.get("list_field")
        file_type = field_config.get("file_type")

        if not field_name:
            spider.logger.error(f"Missing 'field' key in config: {field_config}")
            self._inc_stat("pipeline/document_extraction/field_configs_invalid")
            return []

        # Extract field value using glom (inline _extract_field_value)
        field_value = self._safe_glom(raw_data, field_name, spider)
        if field_value is None:
            return []

        match field_type:
            case "list":
                return self._process_list_field(
                    field_name, field_value, list_field, file_type, spider
                )
            case "single":
                return self._process_single_field(field_name, field_value, file_type)
            case _:
                spider.logger.error(
                    f"Invalid field_type '{field_type}' in {field_config}, expected 'list' or 'single'"
                )
                self._inc_stat("pipeline/document_extraction/field_types_invalid")
                return []

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Extract configured fields from raw_data into documents list.
        """
        adapter = ItemAdapter(item)

        # Get document_fields from item (injected by DocumentFieldsInjectionPipeline)
        document_fields = adapter.get(FIELD_DOCUMENT_FIELDS)
        if not document_fields:
            self._inc_stat("pipeline/document_extraction/items_dropped_no_config")
            raise DropItem(
                f"No '{FIELD_DOCUMENT_FIELDS}' found in item (should be injected by DocumentFieldsInjectionPipeline)",
                log_level="WARNING",
            )

        raw_data = adapter.get(FIELD_RAW_DATA)
        if not raw_data:
            self._inc_stat("pipeline/document_extraction/items_dropped_no_raw_data")
            raise DropItem(
                f"No '{FIELD_RAW_DATA}' found in item, skipping document extraction",
                log_level="ERROR",
            )

        documents = []
        for field_config in document_fields:
            field_documents = self._process_field_config(field_config, raw_data, spider)
            documents.extend(field_documents)

        # Filter out invalid documents
        valid_documents = [doc for doc in documents if self._is_valid_document(doc, spider)]

        # Optional: drop item if no valid documents
        if not valid_documents:
            self._inc_stat("pipeline/document_extraction/items_dropped_no_valid_docs")
            raise DropItem(
                f"No valid documents extracted from {adapter.get(FIELD_SOURCE_URL)}",
                log_level="WARNING",
            )

        ensure_item_field(item, FIELD_DOCUMENTS)
        adapter[FIELD_DOCUMENTS] = valid_documents

        # Clean up temporary configuration field
        if FIELD_DOCUMENT_FIELDS in item.fields:
            del item[FIELD_DOCUMENT_FIELDS]

        num_documents = len(valid_documents)
        num_filtered = len(documents) - num_documents
        num_urls = sum(1 for doc in valid_documents if "url" in doc)
        num_content = sum(1 for doc in valid_documents if "content" in doc)

        spider.logger.debug(
            f"Extracted {num_documents} documents "
            f"({num_urls} URLs, {num_content} content, {num_filtered} filtered)"
        )

        self._inc_stat("pipeline/document_extraction/items_processed")
        self._inc_stat("pipeline/document_extraction/total_documents_extracted", num_documents)
        self._inc_stat("pipeline/document_extraction/documents_filtered", num_filtered)
        self._inc_stat("pipeline/document_extraction/url_documents", num_urls)
        self._inc_stat("pipeline/document_extraction/content_documents", num_content)

        return item

    def _is_valid_document(self, doc: dict[str, Any], spider: Spider) -> bool:
        """
        Validate a document has required fields.
        """
        # Must have either 'url' or 'content'
        if not doc.get("url") and not doc.get("content"):
            spider.logger.debug(f"Document missing both url and content: {doc.get('field')}")
            return False

        # Must have a field name
        if not doc.get("field"):
            spider.logger.debug("Document missing field name")
            return False

        return True
