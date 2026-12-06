"""Spider-specific configuration models."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from modern_greek_scraper.config.models.autothrottle import AutoThrottleConfig


class DocumentFieldConfig(BaseModel):
    """
    Configuration for a document field to extract.

    Attributes:
        field: Field name in raw_data (supports dot notation for nested fields)
        field_type: Either 'single' for one value or 'list' for array of values
        list_field: When field_type is 'list', which sub-field to extract from each item
        file_type: Type of document file (pdf, docx, txt, etc.)
    """

    field: str = Field(description="Field name in raw_data (supports dot notation)")
    field_type: Literal["single", "list"] = Field(
        default="single", description="Whether field contains single value or list"
    )
    list_field: str | None = Field(
        default=None, description="Sub-field to extract when field_type is 'list'"
    )
    file_type: str | None = Field(
        default=None, description="Type of document file (pdf, docx, txt, etc.)"
    )

    @model_validator(mode="after")
    def validate_list_field(self):
        """
        Warn if field_type is 'list' but no list_field is specified.
        """
        if self.field_type == "list" and not self.list_field:
            # This is valid - list_field is optional even for lists
            pass
        return self


class ProxyConfig(BaseModel):
    """
    Proxy configuration for spiders.

    Attributes:
        enabled: Whether proxy is enabled
        url: Proxy URL (e.g., socks5://haproxy:8888, http://localhost:60860)
    """

    enabled: bool = Field(description="Whether proxy is enabled")
    url: str = Field(description="Proxy URL")

    @model_validator(mode="after")
    def validate_proxy_config(self):
        """
        Ensure URL is provided when proxy is enabled.
        """
        if self.enabled and not self.url:
            raise ValueError("Proxy URL must be provided when proxy is enabled")
        return self


class SpiderConfig(BaseModel):
    """
    Configuration for a specific spider.

    Attributes:
        allowed_domains: List of allowed domains for the spider
        start_urls: List of URLs where the spider will start crawling
        concurrent_requests: Maximum number of concurrent requests
        download_delay: Delay between requests in seconds
        proxy: Proxy configuration for both Scrapy and Playwright
        params: API request parameters
        document_fields: List of document field configurations to extract
    """

    allowed_domains: list[str] | None = Field(
        default=None, description="List of allowed domains for the spider"
    )
    start_urls: list[str] | None = Field(
        default=None, description="List of URLs where the spider will start crawling"
    )
    base_url: str | None = Field(
        default=None,
        description="Base URL for API requests (for spiders that build URLs dynamically)",
    )
    concurrent_requests: int | None = Field(
        default=None, description="Maximum number of concurrent requests"
    )
    concurrent_requests_per_domain: int | None = Field(
        default=None, description="Maximum concurrent requests per domain"
    )
    concurrent_items: int | None = Field(
        default=None, description="Maximum number of concurrent items processed through pipelines"
    )
    download_delay: int | float | None = Field(
        default=None, description="Delay between requests in seconds"
    )
    autothrottle: AutoThrottleConfig | None = Field(
        default=None, description="AutoThrottle settings override for this spider"
    )
    proxy: ProxyConfig | None = Field(default=None, description="Proxy configuration")
    params: dict[str, Any] | None = Field(default=None, description="API request parameters")
    document_fields: list[DocumentFieldConfig] | None = Field(
        default=None, description="Document fields to extract from scraped data"
    )

    def get_params(self) -> dict[str, Any]:
        """
        Get API request parameters.

        Returns:
            Dictionary of API parameters, or empty dict if none configured
        """
        return dict(self.params) if self.params else {}

    def to_scrapy_settings(self) -> dict[str, Any]:
        """
        Convert spider config to Scrapy custom_settings dictionary.

        Returns:
            Dictionary of Scrapy settings (excluding DOWNLOADER_MIDDLEWARES).
            Only includes settings that are explicitly configured (non-None values).
        """
        settings = {}
        if self.concurrent_requests is not None:
            settings["CONCURRENT_REQUESTS"] = self.concurrent_requests
        if self.concurrent_requests_per_domain is not None:
            settings["CONCURRENT_REQUESTS_PER_DOMAIN"] = self.concurrent_requests_per_domain
        if self.concurrent_items is not None:
            settings["CONCURRENT_ITEMS"] = self.concurrent_items
        if self.download_delay is not None:
            settings["DOWNLOAD_DELAY"] = self.download_delay
        if self.autothrottle is not None:
            settings["AUTOTHROTTLE_ENABLED"] = self.autothrottle.enabled
            settings["AUTOTHROTTLE_START_DELAY"] = self.autothrottle.start_delay_secs
            settings["AUTOTHROTTLE_MAX_DELAY"] = self.autothrottle.max_delay_secs
            settings["AUTOTHROTTLE_TARGET_CONCURRENCY"] = self.autothrottle.target_concurrency
            settings["AUTOTHROTTLE_DEBUG"] = self.autothrottle.debug
        return settings


class SpidersConfig(BaseModel):
    """
    Configuration for all spiders.

    Spider configurations are stored as a flexible dictionary to allow
    dynamic spider registration without code changes.
    """

    spiders: dict[str, SpiderConfig] = Field(
        default_factory=dict, description="Spider configurations keyed by spider name"
    )

    def get_spider_config(self, spider_name: str) -> SpiderConfig:
        """
        Get configuration for a specific spider.

        Args:
            spider_name: Name of the spider

        Returns:
            SpiderConfig for the requested spider

        Raises:
            KeyError: If spider configuration is not found
        """
        if spider_name not in self.spiders:
            raise KeyError(f"No configuration found for spider: {spider_name}")
        return self.spiders[spider_name]

    def get_scrapy_settings(self, spider_name: str) -> dict[str, Any]:
        """
        Get Scrapy custom_settings for a specific spider.

        Args:
            spider_name: Name of the spider

        Returns:
            Dictionary of Scrapy settings

        Raises:
            KeyError: If spider configuration is not found
        """
        spider_config = self.get_spider_config(spider_name)
        return spider_config.to_scrapy_settings()
