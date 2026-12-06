"""Spider for Greek government decrees from data.gov.gr API."""

from collections.abc import AsyncGenerator

import orjson
import scrapy
from scrapy.http import Response

from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.base import BaseSpider
from modern_greek_scraper.spiders.decorators import handle_parse_errors


class GovEtDecreesSpider(BaseSpider):
    """Scrapes Greek government decrees from data.gov.gr API."""

    name = "gov_et_decrees"

    @handle_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """
        Parse API response containing decree entries array.
        """
        data = orjson.loads(response.text)

        if not isinstance(data, list):
            self.logger.error(f"Expected list, got {type(data).__name__}")
            return

        self.logger.info(f"Processing {len(data)} decree entries from API")

        for decree_data in data:
            if not isinstance(decree_data, dict):
                self.logger.warning(f"Skipping non-dict entry: {type(decree_data).__name__}")
                continue

            item = SchemaInferredItem.from_dict(decree_data)
            item = self.add_source_metadata(item, response)
            yield item
