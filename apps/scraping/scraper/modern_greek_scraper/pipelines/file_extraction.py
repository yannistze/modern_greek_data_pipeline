"""File content extraction pipeline for PDF, DOCX, CSV, GZ, and TXT files."""

import csv
from collections.abc import Callable
from functools import wraps
from pathlib import Path

import scrapy
from docx import Document
from isal import igzip
from itemadapter import ItemAdapter
from pypdf import PdfReader
from scrapy import Spider
from scrapy.exceptions import DropItem

from modern_greek_scraper.constants import (
    FIELD_DOCUMENTS,
    FIELD_RAW_DATA_IDX,
    FIELD_SOURCE_URL,
)
from modern_greek_scraper.pipelines.base import BasePipeline


def file_extraction_handler(file_type: str) -> Callable:
    """
    Decorator to handle common file extraction patterns.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(self, file_path: Path, spider: Spider) -> str | None:
            try:
                content = func(self, file_path, spider)
                self._inc_stat(f"pipeline/file_content/{file_type}_extracted")
                return content if content else None
            except Exception as e:
                spider.logger.error(f"{file_type.upper()} extraction failed for {file_path}: {e}")
                self._inc_stat(f"pipeline/file_content/{file_type}_failed")
                return None

        return wrapper

    return decorator


class FileContentExtractionPipeline(BasePipeline):
    """Extract text content from local files (PDF, DOCX, CSV, TXT)."""

    @file_extraction_handler("pdf")
    def _extract_text_from_pdf(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract text from PDF file.
        """
        text_parts = []
        with open(file_path, "rb") as pdf_file:
            pdf_reader = PdfReader(pdf_file)
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                except Exception as e:
                    spider.logger.warning(
                        f"Page {page_num} extraction failed in {file_path.name}: {e}"
                    )

        return "\n\n".join(text_parts).strip()

    @file_extraction_handler("docx")
    def _extract_text_from_docx(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract text from DOCX file.
        """
        doc = Document(str(file_path))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n\n".join(paragraphs).strip()

    @file_extraction_handler("csv")
    def _extract_text_from_csv(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract text from CSV file.
        """
        rows = []
        with open(file_path, encoding="utf-8", newline="") as csv_file:
            reader = csv.reader(csv_file)
            for row in reader:
                rows.append(",".join(row))

        return "\n".join(rows).strip()

    @file_extraction_handler("txt")
    def _extract_text_from_txt(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract text from TXT file.
        """
        with open(file_path, encoding="utf-8") as txt_file:
            return txt_file.read().strip()

    @file_extraction_handler("gz")
    def _extract_text_from_gz(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract text from a gzip-compressed text file using python-isal for performance.
        """
        with igzip.open(file_path, "rt", encoding="utf-8") as gz_file:
            return gz_file.read().strip()

    def _get_file_extension(self, file_path: Path) -> str:
        """
        Get lowercase file extension without the dot.
        """
        return file_path.suffix.lower().lstrip(".")

    def _extract_content_from_file(self, file_path: Path, spider: Spider) -> str | None:
        """
        Extract content from file based on extension.
        """
        if not file_path.exists():
            spider.logger.warning(f"File not found: {file_path}")
            self._inc_stat("pipeline/file_content/file_not_found")
            return None

        extension = self._get_file_extension(file_path)

        extractors = {
            "pdf": self._extract_text_from_pdf,
            "docx": self._extract_text_from_docx,
            "doc": self._extract_text_from_docx,
            "csv": self._extract_text_from_csv,
            "txt": self._extract_text_from_txt,
            "gz": self._extract_text_from_gz,
        }

        extractor = extractors.get(extension)
        if extractor:
            return extractor(file_path, spider)

        spider.logger.debug(f"No extractor available for file type '{extension}': {file_path.name}")
        self._inc_stat("pipeline/file_content/unsupported_format")
        return None

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Process documents and extract content from local files.
        """
        adapter = ItemAdapter(item)
        documents = adapter.get(FIELD_DOCUMENTS)

        if documents is None:
            self._inc_stat("pipeline/file_content/items_missing_documents")
            raw_data_idx = adapter.get(FIELD_RAW_DATA_IDX, "unknown")
            source_url = adapter.get(FIELD_SOURCE_URL, "unknown")
            raise DropItem(
                f"No 'documents' field found in item (raw_data_idx={raw_data_idx}, source={source_url}). "
                f"This pipeline requires DocumentExtractionPipeline to run first.",
                log_level="ERROR",
            )

        if not isinstance(documents, list):
            self._inc_stat("pipeline/file_content/documents_invalid_type")
            raise DropItem(
                f"'documents' must be list, got {type(documents).__name__}. "
                f"Check DocumentExtractionPipeline output.",
                log_level="ERROR",
            )

        num_processed = 0
        num_skipped = 0
        num_extracted = 0
        num_empty = 0
        failed_extraction_indices = []

        for idx, doc in enumerate(documents):
            if not isinstance(doc, dict):
                continue

            local_path = doc.get("local_path")
            # Skip if no local file to extract from, or if content was already extracted.
            # Content-only documents (no "url") never have a local_path, so the first
            # condition implicitly covers them too.
            if not local_path or (doc.get("content") and doc["content"].strip()):
                num_skipped += 1
                continue

            file_path = Path(local_path)
            content = self._extract_content_from_file(file_path, spider)
            num_processed += 1

            if content and content.strip():
                documents[idx]["content"] = content
                num_extracted += 1
                spider.logger.debug(
                    f"Extracted {len(content)} chars from {file_path.name} ({doc.get('field', 'unknown')})"
                )
            else:
                num_empty += 1
                field = doc.get("field", "unknown")
                spider.logger.warning(
                    f"Empty or failed content extraction from {file_path.name} ({field}), "
                    f"removing document from processing"
                )
                failed_extraction_indices.append(idx)

        # Remove documents with failed/empty extraction (iterate in reverse to maintain indices)
        for idx in reversed(failed_extraction_indices):
            documents.pop(idx)

        adapter[FIELD_DOCUMENTS] = documents

        num_failed = num_processed - num_extracted - num_empty

        self._inc_stat("pipeline/file_content/items_processed")
        self._inc_stat("pipeline/file_content/documents_processed", num_processed)
        self._inc_stat("pipeline/file_content/documents_skipped", num_skipped)
        self._inc_stat("pipeline/file_content/content_extracted_success", num_extracted)
        self._inc_stat("pipeline/file_content/content_empty", num_empty)
        self._inc_stat("pipeline/file_content/content_extracted_failed", num_failed)

        if num_extracted > 0:
            spider.logger.info(
                f"Extracted content from {num_extracted}/{num_processed} files "
                f"({num_skipped} skipped, {num_empty} empty, {num_failed} failed)"
            )

        return item
