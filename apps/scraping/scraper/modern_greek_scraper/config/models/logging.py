"""Logging configuration model."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class LoggingConfig(BaseModel):
    """
    Validation model for logging configuration settings.

    Attributes:
        log_level: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None or empty, file logging is disabled
        log_stdout: Whether to output logs to stdout
    """

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        description="Logging level for the scraper"
    )
    log_file: Path | None = Field(
        description="Path to log file. Set to None or empty string to disable file logging"
    )
    log_stdout: bool = Field(description="Whether to output logs to stdout")

    @field_validator("log_file", mode="before")
    @classmethod
    def validate_log_file(cls, v):
        """
        Validate and normalize log_file path.
        """
        if v is None or v == "":
            return None

        if isinstance(v, str):
            v = Path(v)
        elif not isinstance(v, Path):
            raise ValueError(f"log_file must be a string or Path, got {type(v)}")

        return v

    @model_validator(mode="after")
    def validate_logging_outputs(self):
        """
        Validate that at least one logging output is enabled.
        """
        if not self.log_file and not self.log_stdout:
            raise ValueError(
                "Invalid logging configuration: At least one logging output must be enabled.\n"
                "Either set 'log_file' to a file path or set 'log_stdout' to true in your settings.yaml"
            )
        return self

    def should_log_to_stdout(self) -> bool:
        """
        Determine if logging to stdout should be enabled.

        Returns the value of log_stdout.
        """
        return self.log_stdout
