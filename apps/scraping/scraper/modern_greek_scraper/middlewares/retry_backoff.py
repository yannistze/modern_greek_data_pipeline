"""Exponential backoff middleware for retries."""

import asyncio
from typing import Any

from scrapy.http import Request, Response

from modern_greek_scraper.config import ConfigManager

__all__ = ["ExponentialRetryBackoffMiddleware"]


class ExponentialRetryBackoffMiddleware:
    """Implements exponential backoff with jitter for request retries."""

    def __init__(
        self,
        crawler: Any,
        base_delay: float,
        max_delay: float,
        jitter: float,
        max_retries: int,
        retry_priority_adjust: int,
    ):
        self.crawler = crawler
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.jitter = jitter
        self.max_retries = max_retries
        self.retry_priority_adjust = retry_priority_adjust

    @classmethod
    def from_crawler(cls, crawler: Any) -> "ExponentialRetryBackoffMiddleware":
        """
        Create middleware instance from crawler configuration.
        """
        config_manager = ConfigManager.get_instance()
        config_manager.load()
        retry_config = config_manager.get_config().scrapy.retry

        return cls(
            crawler=crawler,
            base_delay=retry_config.backoff.base_delay_secs,
            max_delay=retry_config.backoff.max_delay_secs,
            jitter=retry_config.backoff.jitter,
            max_retries=retry_config.retry_times,
            retry_priority_adjust=retry_config.retry_priority_adjust,
        )

    def _calculate_delay(self, retry_count: int) -> float:
        """
        Calculate exponential backoff delay: min(base * jitter^retry, max).
        """
        delay = self.base_delay * (self.jitter**retry_count)
        return min(delay, self.max_delay)

    async def _retry(self, request: Request, reason: str) -> Request | None:
        """
        Return a retry request with exponential backoff, or None if retries exhausted.
        """
        logger = self.crawler.spider.logger
        retry_count = request.meta.get("retry_times", 0)

        if retry_count >= self.max_retries:
            logger.error(f"Gave up retrying {request.url} after {retry_count} attempts: {reason}")
            return None

        retry_count += 1
        delay = self._calculate_delay(retry_count)

        logger.debug(
            f"Retry {retry_count}/{self.max_retries} for {request.url} - "
            f"waiting {delay:.2f}s - {reason}"
        )

        await asyncio.sleep(delay)

        retry_request = request.copy()
        retry_request.meta["retry_times"] = retry_count
        retry_request.dont_filter = True
        retry_request.priority = request.priority + self.retry_priority_adjust

        return retry_request

    @staticmethod
    def _is_proxy_tunnel_error(reason: str) -> bool:
        return "TunnelError" in reason and "503" in reason

    async def process_response(self, request: Request, response: Response) -> Request | Response:
        """
        Retry requests that receive retryable HTTP status codes (e.g. 504).
        """
        retry_codes = set(self.crawler.settings.getlist("RETRY_HTTP_CODES", []))
        if response.status not in retry_codes:
            return response

        retry_request = await self._retry(request, f"HTTP {response.status}")
        return retry_request if retry_request is not None else response

    async def process_exception(self, request: Request, exception: Exception) -> Request | None:
        """
        Retry requests that raise a download exception.
        """
        reason = str(exception)
        retry_request = await self._retry(request, reason)
        if retry_request is not None and self._is_proxy_tunnel_error(reason):
            retry_request.meta.pop("proxy", None)
            retry_request.meta["skip_proxy"] = True
        return retry_request
