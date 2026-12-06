"""Custom download handler for file downloads with Playwright."""

import asyncio

from playwright.async_api import (
    Download as PlaywrightDownload,
)
from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    Page,
)
from playwright.async_api import (
    Response as PlaywrightResponse,
)
from scrapy import Request, Spider
from scrapy_playwright.handler import Download, ScrapyPlaywrightDownloadHandler

from modern_greek_scraper.config.manager import ConfigManager


class PlaywrightFileDownloadHandler(ScrapyPlaywrightDownloadHandler):
    """
    Extended Playwright handler that properly handles file downloads (PDFs, DOCs, etc.).

    When request.meta["playwright_file_download"] is True (default), this handler
    intercepts download events and returns the file content as the response body.
    """

    # Download-related error messages that indicate a file is being downloaded
    DOWNLOAD_ERROR_PATTERNS = (
        "Download is starting",
        "net::ERR_ABORTED",
        "NS_BINDING_ABORTED",
    )

    async def _get_response_and_download(
        self, request: Request, page: Page, spider: Spider
    ) -> tuple[PlaywrightResponse | None, Download | None]:
        """
        Handle file downloads by intercepting download events.
        """
        # If file download mode is disabled, use default handler
        if not request.meta.get("playwright_file_download", True):
            return await super()._get_response_and_download(request, page, spider)

        download = Download()
        download_started = asyncio.Event()
        download_ready = asyncio.Event()

        async def _handle_download(dwnld: PlaywrightDownload) -> None:
            """
            Process Playwright download event.
            """
            download_started.set()
            self.stats.inc_value("playwright/download_count")
            try:
                if failure := await dwnld.failure():
                    raise RuntimeError(f"Download failed for {dwnld.url}: {failure}")
                download.body = (await dwnld.path()).read_bytes()
                download.url = dwnld.url
                download.suggested_filename = dwnld.suggested_filename
            except Exception as ex:
                download.exception = ex
            finally:
                download_ready.set()

        async def _handle_response(response: PlaywrightResponse) -> None:
            """
            Capture response metadata.
            """
            download.response_status = response.status
            download.headers = await response.all_headers()
            download_started.set()

        # Set up event listeners
        page.on("download", _handle_download)
        page.on("response", _handle_response)

        # Navigate to URL and handle download errors
        response: PlaywrightResponse | None = None
        page_goto_kwargs = request.meta.get("playwright_page_goto_kwargs", {})
        page_goto_kwargs.pop("url", None)

        try:
            response = await page.goto(url=request.url, **page_goto_kwargs)
        except PlaywrightError as err:
            # Check if error is due to download starting
            if not any(pattern in str(err) for pattern in self.DOWNLOAD_ERROR_PATTERNS):
                raise

            spider.logger.debug(f"Download triggered for {request.url}, waiting for completion")
            await download_started.wait()

            # Raise if no content (204 No Content)
            if download.response_status == 204:
                raise err

            config = ConfigManager.get_instance().get_config()
            timeout = config.scrapy.downloader.download_timeout_secs
            try:
                await asyncio.wait_for(download_ready.wait(), timeout=timeout)
            except TimeoutError as err:
                raise PlaywrightError(
                    f"Timed out waiting for download to complete after {timeout}s: {request.url}"
                ) from err
        finally:
            # Clean up event listeners
            page.remove_listener("download", _handle_download)
            page.remove_listener("response", _handle_response)

        return response, download if download else None
