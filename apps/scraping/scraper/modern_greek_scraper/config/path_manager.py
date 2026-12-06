"""Path manager for resolving and creating directory paths."""

import random
import string
from datetime import datetime
from pathlib import Path

from modern_greek_scraper.config.models import ScraperConfig

__all__ = ["PathManager"]


class PathManager:
    """
    Manages path resolution and directory creation for the scraper.

    Separates path-related logic from config models, handling resolution,
    timestamp generation, and automatic directory creation.
    """

    def __init__(self, config: ScraperConfig):
        self.config = config

    def _resolve_path(self, path: Path) -> Path:
        """
        Resolve path relative to base_dir and create it if needed.
        """
        resolved = path if path.is_absolute() else self.config.base_dir / path
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def get_cache_dir(self) -> str:
        """
        Get HTTP cache directory path.
        """
        cache_dir = self._resolve_path(self.config.scrapy.http_cache.cache_dir)
        return str(cache_dir)

    def get_log_file(self) -> str | None:
        """
        Get timestamped log file path, or None if logging to file is disabled.
        """
        if self.config.scrapy.logging.log_file is None:
            return None

        log_file = self.config.scrapy.logging.log_file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=6))
        timestamped_filename = f"{log_file.stem}_{timestamp}_{suffix}{log_file.suffix}"
        logs_dir = self._resolve_path(Path("logs"))

        return str(logs_dir / timestamped_filename)

    def get_output_dir(self, spider_name: str) -> str:
        """
        Get output directory path organized by spider name.
        """
        base_output = self.config.scrapy.output_dir
        full_output_path = base_output / spider_name

        output_dir = self._resolve_path(full_output_path)
        return str(output_dir)

    def get_base_dir(self) -> Path:
        """
        Get base directory.
        """
        return self.config.base_dir
