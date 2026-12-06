"""Exponential backoff configuration model."""

from pydantic import BaseModel, Field, model_validator


class BackoffConfig(BaseModel):
    """
    Validation model for exponential backoff configuration settings.

    Attributes:
        base_delay_secs: Base delay in seconds for exponential backoff
        max_delay_secs: Maximum delay in seconds to cap exponential growth
        jitter: Jitter multiplier for exponential growth
    """

    base_delay_secs: int = Field(gt=0, description="Base delay in seconds")
    max_delay_secs: int = Field(gt=0, description="Maximum delay in seconds")
    jitter: float = Field(gt=0, description="Jitter multiplier for exponential growth")

    @model_validator(mode="after")
    def validate_max_greater_than_base(self):
        """
        Ensure max_delay_secs is greater than base_delay_secs.
        """
        if self.max_delay_secs <= self.base_delay_secs:
            raise ValueError(
                f"max_delay_secs ({self.max_delay_secs}) must be greater than "
                f"base_delay_secs ({self.base_delay_secs})"
            )
        return self
