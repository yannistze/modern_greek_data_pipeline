"""Shared decorators for database operations."""

from collections.abc import Callable
from functools import wraps

from scrapy.utils.log import logger

__all__ = ["handle_db_errors"]


def handle_db_errors(default=None) -> Callable:
    """
    Decorator for database error handling with logging.
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                operation = func.__name__.replace("_", " ")
                logger.error(f"Failed to {operation}: {e}", exc_info=True)
                return default

        return wrapper

    return decorator
