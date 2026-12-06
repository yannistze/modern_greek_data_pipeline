"""Base spider for fetching domain-specific pages from Common Crawl archives."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import AsyncGenerator
from io import BytesIO
from typing import Any
from urllib.parse import urlencode, urlparse

import orjson
import scrapy
from scrapy.http import Response
from warcio.archiveiterator import ArchiveIterator

from modern_greek_scraper.constants import FIELD_SOURCE_URL_RAW
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.decorators import handle_parse_errors
from modern_greek_scraper.spiders.pagination import PaginationSpider

__all__ = ["CommonCrawlSpider"]

_COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
_CDX_API_URL = "https://index.commoncrawl.org/{crawl_id}-index"
_WARC_BASE_URL = "https://data.commoncrawl.org/{filename}"


class CommonCrawlSpider(PaginationSpider):
    """
    Abstract base spider that fetches pages for a target domain from all
    Common Crawl archives using CDX index + WARC byte-ranges.

    Flow:
        1. Fetch collinfo.json → crawl list (newest → oldest)
        2. For each crawl: resume from checkpoint, paginate CDX API page by page
        3. For each CDX record call parse_warc_response()

    Subclasses must:
        - Set `name`
        - Add a config.yaml entry with `base_url`
        - Implement parse_warc_response()

    config.yaml entry example::

        my_spider:
          <<: *base_common_crawl_custom_settings
          base_url: https://example.gr           # CDX pattern: example.gr/*
          # or scope to a path prefix:
          # base_url: https://example.gr/news/   # CDX pattern: example.gr/news/*
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._crawls_newest_first: list[dict] = []

        self._cdx_base_params = {
            "url": self._parse_cdx_target(self.base_url),
            "output": "json",
            "filter": "status:200",
        }

        self.logger.info(f"Common Crawl spider targeting: {self._cdx_base_params['url']}")

    # -------------------------------------------------------------------------
    # Abstract interface — subclasses implement this only
    # -------------------------------------------------------------------------

    @abstractmethod
    def parse_warc_response(self, html: str) -> dict[str, Any] | None:
        """
        Parse HTML extracted from a WARC record.

        The base spider handles all fetching, decompression, metadata merging,
        and item creation. The emitted item automatically includes ``cdx_record``,
        ``crawl``, and ``warc`` sub-dicts alongside the returned fields.

        Returns:
            Dict of extracted fields to emit as an item, or None to skip the record.
            Do not include ``_source_url`` — set automatically from ``cdx_record["url"]``.
        """

    # -------------------------------------------------------------------------
    # URL helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _parse_cdx_target(base_url: str) -> str:
        """
        Derive the CDX URL pattern from `base_url`.

        Example: "https://example.gr" → "example.gr/*"
        """
        parsed = urlparse(base_url)
        domain = parsed.netloc
        if not domain:
            raise ValueError(f"Could not derive domain from base_url '{base_url}'")
        path_prefix = parsed.path.rstrip("/")
        return f"{domain}{path_prefix}/*"

    def _build_cdx_url(self, crawl_id: str) -> str:
        """Build the base CDX API URL for a crawl (used as checkpoint key)."""
        base = _CDX_API_URL.format(crawl_id=crawl_id)
        return f"{base}?{urlencode(self._cdx_base_params)}"

    def _build_cdx_num_pages_url(self, crawl_id: str) -> str:
        """Build the showNumPages URL to discover total page count for a crawl."""
        return f"{self._build_cdx_url(crawl_id)}&showNumPages=true"

    def _build_cdx_page_url(self, crawl_id: str, page_no: int) -> str:
        """Build the CDX page URL. page_no is 0-indexed."""
        return f"{self._build_cdx_url(crawl_id)}&{urlencode({'page': page_no})}"

    # -------------------------------------------------------------------------
    # Entry point
    # -------------------------------------------------------------------------

    async def start(self) -> AsyncGenerator[scrapy.Request]:
        """Initialise checkpoint tracking then fetch the crawl list."""
        await self.init_pagination_checkpoint()

        self.logger.info(f"Fetching crawl list from {_COLLINFO_URL}")

        yield scrapy.Request(url=_COLLINFO_URL, callback=self.parse_crawl_list)

    # -------------------------------------------------------------------------
    # Stage 1 — crawl list
    # -------------------------------------------------------------------------

    async def parse_crawl_list(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """Parse collinfo.json and yield a showNumPages request per crawl, newest first."""
        self._crawls_newest_first = sorted(
            response.json(),
            key=lambda e: e.get("to") or e.get("from") or e.get("name") or "",
            reverse=True,
        )

        self.logger.info(
            f"Found {len(self._crawls_newest_first)} Common Crawl archives:\n"
            + "\n".join(f"  - {c['name']} ({c['id']})" for c in self._crawls_newest_first)
        )

        for crawl in self._crawls_newest_first:
            yield scrapy.Request(
                url=self._build_cdx_num_pages_url(crawl["id"]),
                callback=self.parse_cdx_num_pages,
                meta={"crawl": crawl},
            )

    # -------------------------------------------------------------------------
    # Stage 1.5 — discover total pages per crawl
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse_cdx_num_pages(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """
        Parse showNumPages response, then yield the first CDX page request.

        The CDX API returns a single JSON object: {"pages": N, "pageSize": M, "blocks": B}.
        Pages are 0-indexed, so valid page numbers are 0 … pages-1.
        """
        crawl: dict = response.meta["crawl"]
        crawl_id = crawl["id"]

        info = orjson.loads(response.text)
        total_pages: int = info.get("pages", 0)

        if total_pages == 0:
            self.logger.info(f"{crawl['name']}: no pages found, skipping")
            return

        start_page = await self.get_start_page(self._build_cdx_url(crawl_id), default_page=0)

        if start_page >= total_pages:
            self.logger.info(
                f"{crawl['name']}: already complete (checkpoint page {start_page} >= {total_pages} total), skipping"
            )
            return

        self.logger.info(
            f"Starting {crawl['name']} ({crawl.get('from')} → {crawl.get('to')}) "
            f"page {start_page}/{total_pages - 1}, target: {self._cdx_base_params['url']}"
        )

        yield scrapy.Request(
            url=self._build_cdx_page_url(crawl_id, start_page),
            callback=self.parse_cdx_page,
            meta={"page_no": start_page, "crawl": crawl, "total_pages": total_pages},
        )

    # -------------------------------------------------------------------------
    # Stage 2 — CDX pagination
    # -------------------------------------------------------------------------

    @handle_parse_errors
    async def parse_cdx_page(self, response: Response) -> AsyncGenerator[scrapy.Request]:
        """
        Parse one CDX page, yield a WARC request per record, then advance to
        the next page or mark the crawl complete.
        """
        page_no: int = response.meta["page_no"]
        crawl: dict = response.meta["crawl"]
        total_pages: int = response.meta["total_pages"]
        crawl_id = crawl["id"]

        cdx_records = []
        for ln in response.text.splitlines():
            if not ln.strip():
                continue
            try:
                r = orjson.loads(ln)
                # Records without "urlkey" are API messages (e.g. {"message": "No Captures found..."})
                if "urlkey" in r:
                    cdx_records.append(r)
            except Exception:
                self.logger.debug(f"{crawl['name']}: skipping invalid JSON line: {ln!r}")

        records_yielded = 0
        for cdx_record in cdx_records:
            response.meta["cdx_record"] = cdx_record
            warc_request = self._build_warc_request(response)
            if warc_request:
                yield warc_request
                records_yielded += 1

        self.logger.info(
            f"{crawl['name']}: page {page_no}/{total_pages - 1} → {len(cdx_records)} CDX records, "
            f"{records_yielded} yielded"
        )

        if cdx_records:
            await self.update_checkpoint(self._build_cdx_url(crawl_id), page_no)

        next_page = page_no + 1
        if next_page >= total_pages:
            await self.delete_checkpoint(self._build_cdx_url(crawl_id))
            self.logger.info(
                f"{crawl['name']}: all {total_pages} pages complete, checkpoint cleared"
            )
            return

        yield scrapy.Request(
            url=self._build_cdx_page_url(crawl_id, next_page),
            callback=self.parse_cdx_page,
            meta={"page_no": next_page, "crawl": crawl, "total_pages": total_pages},
        )

    # -------------------------------------------------------------------------
    # Stage 3 — WARC fetch → parse_warc_response
    # -------------------------------------------------------------------------

    def _build_warc_request(self, response: Response) -> scrapy.Request | None:
        """Return a WARC byte-range Request for a parsed CDX record, or None."""
        cdx_record: dict = response.meta["cdx_record"]
        crawl: dict = response.meta["crawl"]
        page_no: int = response.meta["page_no"]

        if not all(
            v is not None and v != ""
            for v in [
                cdx_record.get("filename"),
                cdx_record.get("offset"),
                cdx_record.get("length"),
                cdx_record.get("url"),
            ]
        ):
            self.logger.debug(f"{crawl['id']}: skipping incomplete CDX record: {cdx_record}")
            return None

        warc_offset = int(cdx_record["offset"])
        warc_length = int(cdx_record["length"])

        return scrapy.Request(
            url=_WARC_BASE_URL.format(filename=cdx_record["filename"]),
            callback=self.parse_warc,
            headers={"Range": f"bytes={warc_offset}-{warc_offset + warc_length - 1}"},
            meta={"page_no": page_no, "crawl": crawl, "cdx_record": cdx_record},
        )

    @handle_parse_errors
    async def parse_warc(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """
        Parse the WARC byte-range using warcio, call parse_warc_response(),
        and emit items.
        """
        crawl: dict = response.meta["crawl"]
        cdx_record: dict = response.meta["cdx_record"]
        warc_record_dict = self._parse_warc_body(response.body)

        if warc_record_dict is None:
            self.logger.warning(f"No response record found in WARC for {cdx_record['url']}")
            return

        html = warc_record_dict.pop("html")

        try:
            record = self.parse_warc_response(html)
        except Exception as exc:
            self.logger.warning(f"parse_warc_response() raised for {cdx_record['url']}: {exc}")
            return

        if record is None:
            return

        item = SchemaInferredItem.from_dict(
            {"cdx_record": cdx_record, "crawl": crawl, **warc_record_dict, **record}
        )
        item = self.add_source_metadata(item, response)
        # Override _source_url: response.url is the WARC S3 URL, not the original page URL
        item[FIELD_SOURCE_URL_RAW] = cdx_record["url"]
        yield item

    @staticmethod
    def _parse_warc_body(body: bytes) -> dict | None:
        """
        Extract the response record from a WARC byte-range body into a structured dict.

        Returns:
            Dict with ``html`` and metadata sub-dicts, or None if no response record found.
        """
        for warc_record in ArchiveIterator(BytesIO(body)):
            if warc_record.rec_type == "response":
                return {
                    "html": warc_record.content_stream().read().decode("utf-8", errors="replace"),
                    "warc": {
                        "rec_type": warc_record.rec_type,
                        "rec_headers": dict(warc_record.rec_headers.headers),
                        "http_headers": dict(warc_record.http_headers.headers)
                        if warc_record.http_headers
                        else {},
                        "content_type": warc_record.content_type,
                        "length": warc_record.length,
                        "format": warc_record.format,
                    },
                }
        return None
