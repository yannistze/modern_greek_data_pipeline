"""Root configuration model."""

from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from modern_greek_scraper.config.models.database import DatabaseConfig
from modern_greek_scraper.config.models.pagination import PaginationConfig
from modern_greek_scraper.config.models.playwright import PlaywrightConfig
from modern_greek_scraper.config.models.scrapy_models import ScrapyConfig
from modern_greek_scraper.config.models.spider import SpiderConfig
from modern_greek_scraper.config.models.storage import StorageConfig


class ScraperConfig(BaseModel):
    """
    Main configuration model that includes all sub-configurations.

    Note: Path generation methods have been moved to PathManager
    for better separation of concerns.

    Attributes:
        base_dir: Base directory for all storage
        user_agents: List of user agents to rotate through
        scrapy: Scrapy-specific configuration
        playwright: Playwright configuration
        database: PostgreSQL database configuration (optional)
        pagination: Global pagination configuration
        url_cache_ttl_days: TTL for URL cache in days (None = never expire)
        spider_custom_settings: Spider custom_settings configurations
    """

    base_dir: Path = Field(description="Base directory for all storage")
    user_agents: list[str] = Field(description="User agents for rotation")
    scrapy: ScrapyConfig = Field(description="Scrapy configuration")
    playwright: PlaywrightConfig = Field(description="Playwright configuration")
    database: DatabaseConfig | None = Field(
        default=None, description="Database configuration (optional)"
    )
    pagination: PaginationConfig = Field(description="Global pagination configuration")
    url_cache_ttl_days: int | None = Field(
        default=None, description="URL cache TTL in days (None = never expire)"
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig, description="Pipeline file storage configuration"
    )
    spider_custom_settings: dict[str, SpiderConfig] = Field(
        default_factory=dict,
        description="Spider custom_settings keyed by spider name",
    )

    @field_validator("base_dir", mode="before")
    @classmethod
    def validate_base_dir(cls, v):
        """
        Validate and convert base_dir to absolute Path.
        """
        if isinstance(v, str):
            v = Path(v)
        elif not isinstance(v, Path):
            raise ValueError(f"base_dir must be a string or Path, got {type(v)}")

        if not v.is_absolute():
            raise ValueError(f"base_dir must be an absolute path, got relative path: {v}")

        return v
