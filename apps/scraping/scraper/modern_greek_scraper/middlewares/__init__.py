"""Scrapy middlewares for modern_greek_scraper."""

from modern_greek_scraper.middlewares.proxy import ProxyMiddleware
from modern_greek_scraper.middlewares.retry_backoff import (
    ExponentialRetryBackoffMiddleware,
)
from modern_greek_scraper.middlewares.user_agent import UserAgentMiddleware

__all__ = [
    "ExponentialRetryBackoffMiddleware",
    "ProxyMiddleware",
    "UserAgentMiddleware",
]
