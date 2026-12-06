"""
Scrapy extension that periodically restarts the Playwright browser.

Firefox accumulates zombie content processes over long runs because the browser
driver does not reap its child processes until the browser is closed. Closing
and relaunching the browser forces the Playwright driver to call wait() on all
child processes, clearing the zombie backlog.

Configuration (in Scrapy settings or spider custom_settings):
    PLAYWRIGHT_BROWSER_RECYCLE_ENABLED: bool  – must be True to activate (default: False)
    PLAYWRIGHT_BROWSER_RECYCLE_REQUESTS: int  – restart every N responses (configured via
                                               playwright.browser_recycle_requests in config.yaml)
"""

from __future__ import annotations

import asyncio

from scrapy import signals
from scrapy.exceptions import NotConfigured
from scrapy.utils.log import logger
from scrapy_playwright.handler import ScrapyPlaywrightDownloadHandler


class PlaywrightBrowserRecycleExtension:
    """
    Restarts the Playwright browser every N downloaded responses to prevent
    Firefox zombie process accumulation on long-running spiders.

    Closing the browser fires _browser_disconnected_callback in scrapy-playwright,
    which cleans up all contexts, calls `del self.browser`, and relaunches on
    the next request via _maybe_launch_browser.
    """

    def __init__(self, recycle_after: int, crawler):
        self.recycle_after = recycle_after
        self.crawler = crawler
        self._response_count = 0

    @classmethod
    def from_crawler(cls, crawler):
        if not crawler.settings.getbool("PLAYWRIGHT_BROWSER_RECYCLE_ENABLED"):
            raise NotConfigured

        recycle_after = crawler.settings.getint("PLAYWRIGHT_BROWSER_RECYCLE_REQUESTS")
        ext = cls(recycle_after=recycle_after, crawler=crawler)
        crawler.signals.connect(ext._response_downloaded, signal=signals.response_downloaded)
        logger.info(
            "PlaywrightBrowserRecycleExtension enabled: browser restart every %d requests",
            recycle_after,
        )
        return ext

    def _get_handler(self) -> ScrapyPlaywrightDownloadHandler | None:
        try:
            handlers = self.crawler.engine.downloader.handlers._handlers
            # Prefer a handler that already has the browser launched (https before http)
            found = None
            for handler in handlers.values():
                if isinstance(handler, ScrapyPlaywrightDownloadHandler):
                    if hasattr(handler, "browser"):
                        return handler
                    found = found or handler
            return found
        except Exception as exc:
            logger.warning("PlaywrightBrowserRecycleExtension: error looking up handler: %s", exc)
        return None

    def _response_downloaded(self, response, request, spider):
        self._response_count += 1
        if self._response_count % self.recycle_after != 0:
            return

        handler = self._get_handler()
        if handler is None:
            return

        logger.info(
            "Recycling Playwright browser after %d requests to reap zombie processes",
            self._response_count,
        )
        asyncio.ensure_future(handler.browser.close())
