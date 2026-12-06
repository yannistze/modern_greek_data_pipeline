"""YAML configuration loader with environment variable support."""

from pathlib import Path

from envyaml import EnvYAML

from modern_greek_scraper.config.exceptions import ConfigLoadError
from modern_greek_scraper.config.models import ScraperConfig

__all__ = ["ConfigLoader"]


class ConfigLoader:
    """Loads and validates YAML configuration with environment variable expansion."""

    DEFAULT_CONFIG_NAME = "config.yaml"

    def __init__(self, default_config_dir: Path | None = None):
        """
        Initialize loader with config directory (defaults to module directory).
        """
        if default_config_dir is None:
            default_config_dir = Path(__file__).parent
        self.default_config_dir = Path(default_config_dir)

    def load(self, config_path: Path | str | None = None) -> ScraperConfig:
        """
        Load and validate configuration from YAML file.
        """
        yaml_path = self._resolve_config_path(config_path)

        try:
            return self._load_from_yaml(yaml_path)
        except FileNotFoundError:
            raise
        except Exception as e:
            raise ConfigLoadError(f"Failed to load configuration from {yaml_path}: {e}") from e

    def _resolve_config_path(self, config_path: Path | str | None) -> Path:
        """
        Resolve config file path (explicit or default).
        """
        if config_path is not None:
            return Path(config_path)
        return self.default_config_dir / self.DEFAULT_CONFIG_NAME

    def _load_from_yaml(self, yaml_path: Path) -> ScraperConfig:
        """
        Load YAML with environment variable expansion and validate.
        """
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

        env_yaml = EnvYAML(str(yaml_path))
        data = env_yaml.export()

        if data is None:
            raise ConfigLoadError(f"Configuration file is empty: {yaml_path}")

        return ScraperConfig(**data)
