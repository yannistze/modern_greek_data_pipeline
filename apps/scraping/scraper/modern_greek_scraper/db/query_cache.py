"""Base query cache for SQL query building and caching."""

from collections.abc import Callable
from typing import ClassVar

from pypika import Schema
from scrapy.utils.log import logger

__all__ = ["BaseQueryCache"]


class BaseQueryCache:
    """Base class for cached SQL query builders."""

    _cache: ClassVar[dict[str, str]] = {}

    @classmethod
    def _get_cached_query(
        cls, operation: str, schema_name: str, table_name: str, query_builder: Callable
    ) -> str:
        """
        Get cached query or build and cache it.
        """
        cache_key = f"{operation}:{schema_name}.{table_name}"
        if cache_key not in cls._cache:
            cls._cache[cache_key] = str(query_builder(schema_name, table_name))
        return cls._cache[cache_key]

    @classmethod
    def _get_table(cls, schema_name: str, table_name: str):
        """
        Helper to get PyPika table object.
        """
        schema = Schema(schema_name)
        return getattr(schema, table_name)

    @classmethod
    def clear_cache(cls) -> None:
        """
        Clear all cached queries.
        """
        cls._cache.clear()
        logger.debug(f"Cleared query cache for {cls.__name__}")

    @classmethod
    def get_cache_stats(cls) -> dict[str, int | list]:
        """
        Get cache statistics.
        """
        return {"size": len(cls._cache), "keys": list(cls._cache.keys())}
