"""HTTP cache configuration model."""

from pathlib import Path

from pydantic import BaseModel, Field


class HttpCacheConfig(BaseModel):
    """
    Validation model for HTTP cache configuration settings.

    Attributes:
        enabled: Whether HTTP caching is enabled
        expiration_secs: Cache expiration time in seconds
        cache_dir: Directory to store cached responses
    """

    enabled: bool = Field(description="Enable HTTP caching")
    expiration_secs: int = Field(ge=0, description="Cache expiration time in seconds")
    cache_dir: Path = Field(description="Directory to store cached responses")
