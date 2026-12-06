"""Scrapy spiders for modern_greek_scraper.

Base spider classes are in this directory.
Concrete spider implementations are in the sources/ subdirectory.
"""

from modern_greek_scraper.spiders.base import BaseSpider
from modern_greek_scraper.spiders.common_crawl import CommonCrawlSpider
from modern_greek_scraper.spiders.huggingface import HuggingFaceSpider
from modern_greek_scraper.spiders.pagination import PaginationSpider
from modern_greek_scraper.spiders.wikimedia import WikiMediaSpider

__all__ = [
    "BaseSpider",
    "CommonCrawlSpider",
    "HuggingFaceSpider",
    "PaginationSpider",
    "WikiMediaSpider",
]
