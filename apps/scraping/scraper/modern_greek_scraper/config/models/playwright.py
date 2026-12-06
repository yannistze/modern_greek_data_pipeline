"""Playwright configuration model."""

from pydantic import BaseModel, Field


class PlaywrightConfig(BaseModel):
    """
    Validation model for Playwright configuration settings.

    Note: Playwright is enabled by registering ScrapyPlaywrightDownloadHandler
    in the spider's DOWNLOAD_HANDLERS setting.

    Attributes:
        browser_type: Browser type to use (chromium, firefox, webkit)
        headless: Whether to run browser in headless mode (no GUI)
        max_contexts: Maximum number of browser contexts
        max_pages_per_context: Maximum pages per browser context
        default_navigation_timeout_ms: Default navigation timeout in milliseconds
        restart_disconnected_browser: Whether to restart browser if disconnected
    """

    browser_type: str = Field(description="Browser type: chromium, firefox, or webkit")
    headless: bool = Field(description="Run browser in headless mode")
    max_contexts: int = Field(ge=1, description="Maximum number of browser contexts")
    max_pages_per_context: int = Field(ge=1, description="Maximum pages per browser context")
    default_navigation_timeout_ms: int = Field(
        ge=1000, description="Default navigation timeout in milliseconds"
    )
    restart_disconnected_browser: bool = Field(description="Restart browser if disconnected")
    browser_recycle_requests: int = Field(
        ge=50, description="Restart browser every N responses to reap zombie processes"
    )
