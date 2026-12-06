"""Scrapy-specific configuration model."""

from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from modern_greek_scraper.config.models.downloader import DownloaderConfig
from modern_greek_scraper.config.models.http_cache import HttpCacheConfig
from modern_greek_scraper.config.models.logging import LoggingConfig
from modern_greek_scraper.config.models.retry import RetryConfig


class ScrapyConfig(BaseModel):
    """
    Scrapy-specific configuration settings.

    Attributes:
        bot_name: Name of the Scrapy bot
        telnet_console_enabled: Whether to enable Telnet console
        reactor_threadpool_maxsize: Maximum size of reactor threadpool for blocking operations
        downloader: Downloader configuration
        http_cache: HTTP cache configuration
        retry: Retry middleware configuration (includes backoff configuration)
        logging: Logging configuration
        output_dir: Output directory for scraped data
    """

    bot_name: str = Field(description="Name of the Scrapy bot")
    telnet_console_enabled: bool = Field(description="Enable Telnet console for debugging")
    reactor_threadpool_maxsize: int = Field(
        description="Maximum size of reactor threadpool for blocking operations"
    )
    concurrent_items: int = Field(
        ge=1, description="Maximum number of concurrent items processed in pipelines"
    )
    downloader: DownloaderConfig = Field(description="Downloader configuration")
    http_cache: HttpCacheConfig = Field(description="HTTP cache configuration")
    retry: RetryConfig = Field(description="Retry middleware configuration")
    logging: LoggingConfig = Field(description="Logging configuration")
    output_dir: Path = Field(description="Output directory for scraped data")

    @field_validator("output_dir", mode="before")
    @classmethod
    def validate_output_dir(cls, v):
        """
        Validate and convert output_dir to Path.
        """
        if isinstance(v, str):
            v = Path(v)
        elif not isinstance(v, Path):
            raise ValueError(f"output_dir must be a string or Path, got {type(v)}")
        return v
