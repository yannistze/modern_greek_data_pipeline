"""Pagination configuration model."""

from pydantic import BaseModel, Field


class PaginationConfig(BaseModel):
    """
    Global pagination configuration.

    Attributes:
        page_size: Number of items per page for all spiders using pagination
    """

    page_size: int = Field(description="Number of items per page for pagination")
