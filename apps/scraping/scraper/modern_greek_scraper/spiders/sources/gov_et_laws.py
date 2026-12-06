"""Spider for Greek government laws from data.gov.gr API."""

from collections.abc import AsyncGenerator

import orjson
import scrapy
from scrapy.http import Response

from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.spiders.base import BaseSpider
from modern_greek_scraper.spiders.decorators import handle_parse_errors


class GovEtLawsSpider(BaseSpider):
    """Scrapes Greek government laws from data.gov.gr API."""

    name = "gov_et_laws"

    @handle_parse_errors
    async def parse(self, response: Response) -> AsyncGenerator[scrapy.Item]:
        """
        Parse API response containing law entries array.
        """
        data = orjson.loads(response.text)

        if not isinstance(data, list):
            self.logger.error(f"Expected list, got {type(data).__name__}")
            return

        self.logger.info(f"Processing {len(data)} law entries from API")

        for law_data in data:
            if not isinstance(law_data, dict):
                self.logger.warning(f"Skipping non-dict entry: {type(law_data).__name__}")
                continue

            item = SchemaInferredItem.from_dict(law_data)
            item = self.add_source_metadata(item, response)
            yield item
