"""Spider for Modern Greek monolingual corpora from the OPUS collection."""

from collections.abc import AsyncGenerator
from urllib.parse import urlencode

import orjson
import scrapy
from glom import glom
from scrapy.http import Response

from modern_greek_scraper.constants import (
    FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES,
    PRIORITY_CONTENT_HASH,
    PRIORITY_DOCUMENT_DOWNLOAD,
    PRIORITY_FILE_CONTENT_EXTRACTION,
    PRIORITY_URL_DEDUPLICATION,
    PRIORITY_URL_HASH,
)
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.pipelines import ensure_item_field
from modern_greek_scraper.spiders.base import BaseSpider
from modern_greek_scraper.spiders.decorators import handle_parse_errors

_MAX_FILE_SIZE_MB = 1024  # 1 GB — skip giants like HPLT, CCMatrix, NLLB

_QUERY_CORPORA = {
    "corpora": True,
    "version": "latest",
    "source": "el",
}

_QUERY_CORPUS = {
    "version": "latest",
    "source": "el",
    "preprocessing": "mono",
}


class ElOpusSpider(BaseSpider):
    """
    Scrapes Modern Greek monolingual text corpora from OPUS (opus.nlpl.eu).

    Two-phase crawl:
      1. Fetch the list of available corpora from the OPUS API.
      2. For each corpus fetch its metadata and yield an item whose 'url' field
         points to the .txt.gz download so the standard download/extraction
         pipeline can retrieve and decompress it.

    Only the plain-text (.txt.gz) entry is yielded per corpus; the tokenised
    (.tok.gz) variant is skipped. Corpora exceeding MAX_FILE_SIZE_MB are also
    skipped.
    """

    name = "el_opus"

    custom_settings = {
        "ITEM_PIPELINES": {
            "modern_greek_scraper.pipelines.hashing.URLHashPipeline": PRIORITY_URL_HASH,
            "modern_greek_scraper.pipelines.url_deduplication.URLDeduplicationPipeline": PRIORITY_URL_DEDUPLICATION,
            "modern_greek_scraper.pipelines.document_download.DocumentDownloadPipeline": PRIORITY_DOCUMENT_DOWNLOAD,
            "modern_greek_scraper.pipelines.file_extraction.FileContentExtractionPipeline": PRIORITY_FILE_CONTENT_EXTRACTION,
            "modern_greek_scraper.pipelines.hashing.ContentHashPipeline": PRIORITY_CONTENT_HASH,
        },
    }

    async def start(self) -> AsyncGenerator[scrapy.Request]:
        yield scrapy.Request(
            url=f"{self.base_url}?{urlencode(_QUERY_CORPORA)}",
            callback=self.parse_corpora,
            meta=self.get_request_meta(),
        )

    @handle_parse_errors
    async def parse_corpora(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """
        Parse the corpora list and follow up with a request per corpus.
        """
        data = orjson.loads(response.text)
        corpora = glom(data, "corpora", default=[])

        self.logger.info(f"Found {len(corpora)} OPUS corpora for source=el")

        for corpus in corpora:
            params = {**_QUERY_CORPUS, "corpus": corpus}
            yield scrapy.Request(
                url=f"{self.base_url}?{urlencode(params)}",
                callback=self.parse,
                meta=self.get_request_meta(corpus=corpus),
            )

    @handle_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """
        Parse corpus metadata and yield one item per .txt.gz entry.
        """
        data = orjson.loads(response.text)
        entries = glom(data, "corpora", default=[])

        corpus = response.meta.get("corpus", "unknown")

        if not entries:
            self.logger.warning(f"No entries found for corpus '{corpus}'")
            return

        for entry in entries:
            url = glom(entry, "url", default="")

            # Skip tokenised variants — only keep plain text
            if not url.endswith(".txt.gz"):
                self.logger.debug(f"Skipping non-txt variant for corpus '{corpus}': {url}")
                continue

            size_mb = glom(entry, "size", default=0) / 1024
            if size_mb > _MAX_FILE_SIZE_MB:
                self.logger.info(
                    f"Skipping '{corpus}': {size_mb:.0f} MB exceeds {_MAX_FILE_SIZE_MB} MB limit"
                )
                continue

            self.logger.info(f"Processing corpus '{corpus}': {url}")

            item = SchemaInferredItem.from_dict(entry)
            item = self.add_source_metadata(item, response)

            # Override the download field name per-corpus so files land in
            # files/{corpus}/ instead of files/url/ (avoids el.txt.gz collision)
            ensure_item_field(item, FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES)
            item[FIELD_DOWNLOAD_FIELD_NAME_OVERRIDES] = {"url": corpus}

            yield item
