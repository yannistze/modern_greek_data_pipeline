"""AutoThrottle configuration model."""

from pydantic import BaseModel, Field


class AutoThrottleConfig(BaseModel):
    """
    Validation model for AutoThrottle configuration settings.

    Attributes:
        enabled: Whether AutoThrottle is enabled
        start_delay_secs: Initial download delay in seconds
        max_delay_secs: Maximum download delay in seconds
        target_concurrency: Target concurrency level
        debug: Whether to enable debug mode
    """

    enabled: bool = Field(description="Enable AutoThrottle extension")
    start_delay_secs: float = Field(ge=0, description="Initial download delay in seconds")
    max_delay_secs: float = Field(ge=0, description="Maximum download delay in seconds")
    target_concurrency: float = Field(gt=0, description="Target concurrency level")
    debug: bool = Field(description="Enable AutoThrottle debug mode")
