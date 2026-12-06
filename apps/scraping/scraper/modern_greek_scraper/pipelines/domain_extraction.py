"""Pipeline to extract the registered domain from FIELD_SOURCE_URL using tldextract."""

import scrapy
import tldextract
from itemadapter import ItemAdapter
from scrapy import Spider

from modern_greek_scraper.constants import FIELD_DOMAIN, FIELD_SOURCE_URL
from modern_greek_scraper.pipelines.base import BasePipeline, ensure_item_field


class DomainExtractionPipeline(BasePipeline):
    """Extracts the registered domain from source_url and stores it in the 'domain' field."""

    async def process_item(self, item: scrapy.Item, spider: Spider) -> scrapy.Item:
        """
        Extract registered domain from source_url.
        """
        adapter = ItemAdapter(item)

        source_url = adapter.get(FIELD_SOURCE_URL)
        if not source_url or not isinstance(source_url, str):
            spider.logger.debug("No source_url found in item, skipping domain extraction")
            self._inc_stat("pipeline/domain_extraction/items_skipped_no_source_url")
            return item

        extracted = tldextract.extract(source_url)
        domain = extracted.registered_domain or extracted.domain

        ensure_item_field(item, FIELD_DOMAIN)
        adapter[FIELD_DOMAIN] = domain

        self._inc_stat("pipeline/domain_extraction/items_processed")
        return item
