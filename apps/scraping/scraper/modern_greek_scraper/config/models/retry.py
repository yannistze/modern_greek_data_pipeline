"""Retry configuration model."""

from pydantic import BaseModel, Field

from modern_greek_scraper.config.models.backoff import BackoffConfig


class RetryConfig(BaseModel):
    """
    Validation model for retry middleware configuration settings.

    Attributes:
        enabled: Whether retry middleware is enabled
        retry_times: Maximum number of times to retry a failed request
        retry_priority_adjust: Priority adjustment for retried requests
        backoff: Exponential backoff configuration for retries
    """

    enabled: bool = Field(description="Enable retry middleware")
    retry_times: int = Field(ge=0, description="Maximum number of times to retry")
    retry_priority_adjust: int = Field(description="Priority adjustment for retried requests")
    backoff: BackoffConfig = Field(description="Exponential backoff configuration")
