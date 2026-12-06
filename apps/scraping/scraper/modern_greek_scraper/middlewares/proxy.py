"""Proxy middleware for setting proxy URL from spider configuration."""

from typing import Any

from scrapy.http import Request

from modern_greek_scraper.config import ConfigManager

__all__ = ["ProxyMiddleware"]


class ProxyMiddleware:
    """Sets proxy URL for requests based on spider configuration.

    Reads proxy config from spider settings and sets request.meta['proxy']
    if enabled. Actual proxy handling is done by Scrapy's HttpProxyMiddleware.

    Configuration is per-spider in config.yaml under:
    spider_custom_settings.<spider_name>.proxy
    """

    def __init__(self):
        self.config_manager = ConfigManager.get_instance()
        self.config_manager.load()

    @classmethod
    def from_crawler(cls, crawler: Any) -> "ProxyMiddleware":
        """
        Create middleware instance from crawler.
        """
        return cls()

    async def process_request(self, request: Request, spider: Any) -> None:
        """
        Set proxy URL in request.meta if enabled for spider.
        """
        if request.meta.get("skip_proxy"):
            return

        if "proxy" in request.meta:
            return

        spider_config = self.config_manager.get_spider_config(spider.name)

        if spider_config is None:
            spider.logger.warning(f"No proxy configuration found for spider: {spider.name}")
            return

        if spider_config.proxy and spider_config.proxy.enabled:
            request.meta["proxy"] = spider_config.proxy.url
            spider.logger.debug(f"Using proxy: {spider_config.proxy.url}")
        else:
            spider.logger.debug("Proxy disabled for this spider")
