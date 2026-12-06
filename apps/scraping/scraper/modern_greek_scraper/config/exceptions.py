"""Configuration-specific exceptions."""


class ConfigError(Exception):
    """Base exception for configuration errors."""

    pass


class ConfigNotLoadedError(ConfigError):
    """Raised when attempting to access config before it's loaded."""

    pass


class ConfigLoadError(ConfigError):
    """Raised when configuration fails to load or validate."""

    pass
