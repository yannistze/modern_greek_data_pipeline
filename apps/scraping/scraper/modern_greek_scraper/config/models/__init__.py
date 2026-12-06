"""Configuration models for the scraper."""

from modern_greek_scraper.config.models.autothrottle import AutoThrottleConfig
from modern_greek_scraper.config.models.core import ScraperConfig
from modern_greek_scraper.config.models.database import DatabaseConfig
from modern_greek_scraper.config.models.downloader import DownloaderConfig
from modern_greek_scraper.config.models.http_cache import HttpCacheConfig
from modern_greek_scraper.config.models.logging import LoggingConfig
from modern_greek_scraper.config.models.playwright import PlaywrightConfig
from modern_greek_scraper.config.models.retry import RetryConfig
from modern_greek_scraper.config.models.scrapy_models import ScrapyConfig
from modern_greek_scraper.config.models.spider import (
    DocumentFieldConfig,
    ProxyConfig,
    SpiderConfig,
    SpidersConfig,
)
from modern_greek_scraper.config.models.storage import StorageConfig

__all__ = [
    "ScraperConfig",
    "ScrapyConfig",
    "DatabaseConfig",
    "DownloaderConfig",
    "HttpCacheConfig",
    "RetryConfig",
    "AutoThrottleConfig",
    "LoggingConfig",
    "PlaywrightConfig",
    "DocumentFieldConfig",
    "ProxyConfig",
    "SpiderConfig",
    "SpidersConfig",
    "StorageConfig",
]
