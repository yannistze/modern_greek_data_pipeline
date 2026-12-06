"""Item pipelines for validation, logging, and output."""

from modern_greek_scraper.pipelines.base import ensure_item_field
from modern_greek_scraper.pipelines.data_processing import (
    LoggingPipeline,
    RawDataNestingPipeline,
    SchemaExtractionPipeline,
    ValidationPipeline,
)
from modern_greek_scraper.pipelines.document_download import DocumentDownloadPipeline
from modern_greek_scraper.pipelines.document_extraction import DocumentExtractionPipeline
from modern_greek_scraper.pipelines.document_fields_injection import (
    DocumentFieldsInjectionPipeline,
)
from modern_greek_scraper.pipelines.file_extraction import FileContentExtractionPipeline
from modern_greek_scraper.pipelines.hashing import ContentHashPipeline, URLHashPipeline
from modern_greek_scraper.pipelines.storage import DocumentStoragePipeline
from modern_greek_scraper.pipelines.url_deduplication import URLDeduplicationPipeline

__all__ = [
    "ensure_item_field",
    "RawDataNestingPipeline",
    "ValidationPipeline",
    "LoggingPipeline",
    "SchemaExtractionPipeline",
    "DocumentFieldsInjectionPipeline",
    "DocumentExtractionPipeline",
    "URLDeduplicationPipeline",
    "DocumentDownloadPipeline",
    "FileContentExtractionPipeline",
    "URLHashPipeline",
    "ContentHashPipeline",
    "DocumentStoragePipeline",
]
