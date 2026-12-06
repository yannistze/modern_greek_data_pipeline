"""Configuration manager for centralized config access."""

import threading
from pathlib import Path
from typing import TYPE_CHECKING

from modern_greek_scraper.config.exceptions import ConfigNotLoadedError
from modern_greek_scraper.config.loader import ConfigLoader
from modern_greek_scraper.config.path_manager import PathManager

if TYPE_CHECKING:
    from modern_greek_scraper.config.models import ScraperConfig

__all__ = ["ConfigManager"]


class ConfigManager:
    """
    Thread-safe singleton configuration manager with lazy loading.

    Example:
        manager = ConfigManager.get_instance()
        manager.load()
        config = manager.get_config()
        cache_dir = manager.paths.get_cache_dir()
    """

    _instance: "ConfigManager | None" = None
    _lock: threading.Lock = threading.Lock()
    _initialized: bool = False

    def __init__(self):
        """
        Private constructor - use get_instance() instead.
        """
        if ConfigManager._initialized:
            raise RuntimeError("Use ConfigManager.get_instance() instead")

        self._config: ScraperConfig | None = None
        self._path_manager: PathManager | None = None
        self._loader: ConfigLoader = ConfigLoader()
        self._is_loaded: bool = False
        ConfigManager._initialized = True

    @classmethod
    def get_instance(cls) -> "ConfigManager":
        """
        Get singleton instance with double-checked locking.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls.__new__(cls)
                    cls._instance.__init__()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """
        Reset singleton instance (for testing only).
        """
        with cls._lock:
            cls._instance = None
            cls._initialized = False

    def load(
        self,
        config_path: Path | str | None = None,
        force_reload: bool = False,
    ) -> None:
        """
        Load configuration from YAML file with environment variable expansion.
        """
        if self._is_loaded and not force_reload:
            return

        self._config = self._loader.load(config_path=config_path)
        self._path_manager = PathManager(self._config)
        self._is_loaded = True

    def get_config(self) -> "ScraperConfig":
        """
        Get loaded configuration.
        """
        if not self._is_loaded or self._config is None:
            raise ConfigNotLoadedError(
                "Configuration not loaded. Call ConfigManager.get_instance().load() first."
            )
        return self._config

    @property
    def paths(self) -> PathManager:
        """
        Get path manager for resolving and creating paths.
        """
        if not self._is_loaded or self._path_manager is None:
            raise ConfigNotLoadedError(
                "Configuration not loaded. Call ConfigManager.get_instance().load() first."
            )
        return self._path_manager

    @property
    def is_loaded(self) -> bool:
        """
        Check if configuration has been loaded.
        """
        return self._is_loaded

    def get_spider_config(self, spider_name: str):
        """
        Get spider-specific configuration.
        """
        config = self.get_config()
        return config.spider_custom_settings.get(spider_name)

    def get_spider_settings(self, spider_name: str) -> dict:
        """
        Get Scrapy settings dictionary for spider.
        """
        spider_config = self.get_spider_config(spider_name)
        if spider_config is None:
            return {}
        return spider_config.to_scrapy_settings()
