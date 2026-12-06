"""
Configuration system for the Modern Greek Scraper.

This module provides a comprehensive configuration management system with:
- Pydantic models for validation
- Singleton ConfigManager for centralized access
- Path management utilities

Example Usage:
    # Initialize and load config
    from modern_greek_scraper.config import ConfigManager

    config_manager = ConfigManager.get_instance()
    config_manager.load()  # Loads default settings.yaml

    # Or load from custom path
    config_manager.load(config_path="/custom/path/settings.yaml")

    # Access configuration
    config = config_manager.get_config()

    # Access path utilities
    cache_dir = config_manager.paths.get_cache_dir()
    log_file = config_manager.paths.get_log_file()
"""

from modern_greek_scraper.config.exceptions import (
    ConfigError,
    ConfigLoadError,
    ConfigNotLoadedError,
)
from modern_greek_scraper.config.loader import ConfigLoader
from modern_greek_scraper.config.manager import ConfigManager
from modern_greek_scraper.config.models import (
    AutoThrottleConfig,
    DownloaderConfig,
    HttpCacheConfig,
    LoggingConfig,
    PlaywrightConfig,
    ProxyConfig,
    ScraperConfig,
    ScrapyConfig,
    SpiderConfig,
    SpidersConfig,
)
from modern_greek_scraper.config.path_manager import PathManager

__all__ = [
    # Manager classes
    "ConfigManager",
    "ConfigLoader",
    "PathManager",
    # Exceptions
    "ConfigError",
    "ConfigNotLoadedError",
    "ConfigLoadError",
    # Models
    "ScraperConfig",
    "ScrapyConfig",
    "DownloaderConfig",
    "HttpCacheConfig",
    "AutoThrottleConfig",
    "LoggingConfig",
    "PlaywrightConfig",
    "ProxyConfig",
    "SpiderConfig",
    "SpidersConfig",
]
