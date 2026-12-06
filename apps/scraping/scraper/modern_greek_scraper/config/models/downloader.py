"""Downloader configuration model."""

from pydantic import BaseModel, Field


class DownloaderConfig(BaseModel):
    """
    Validation model for downloader configuration settings.

    Attributes:
        robotstxt_obey: Whether to obey robots.txt rules
        concurrent_requests: Maximum concurrent requests
        download_delay_secs: Delay between requests to same website in seconds
        download_timeout_secs: Timeout for downloading a page in seconds
        concurrent_requests_per_domain: Concurrent requests per domain
        concurrent_requests_per_ip: Concurrent requests per IP
        cookies_enabled: Whether cookies are enabled
    """

    robotstxt_obey: bool = Field(description="Obey robots.txt rules")
    concurrent_requests: int = Field(ge=1, description="Maximum number of concurrent requests")
    download_delay_secs: float = Field(ge=0, description="Download delay in seconds")
    download_timeout_secs: int = Field(ge=1, description="Download timeout in seconds")
    concurrent_requests_per_domain: int = Field(
        ge=1, description="Maximum concurrent requests per domain"
    )
    concurrent_requests_per_ip: int = Field(ge=0, description="Maximum concurrent requests per IP")
    cookies_enabled: bool = Field(description="Enable cookies")
    download_warnsize: int = Field(
        ge=0, description="Warn when response exceeds this size in bytes (0 = disabled)"
    )
    download_maxsize: int = Field(
        ge=0, description="Maximum response size in bytes before aborting (0 = disabled)"
    )
    download_fail_on_dataloss: bool = Field(
        description="Whether to fail on truncated/incomplete responses"
    )
