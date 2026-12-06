"""Decorators for spider parse methods."""

from functools import wraps

import orjson

__all__ = ["handle_parse_errors", "handle_pagination_parse_errors"]


def handle_parse_errors(parse_func):
    """
    Decorator to handle and log parse errors while re-raising for retries.

    Logs orjson.JSONDecodeError and generic exceptions with function name context,
    then re-raises them to allow Scrapy's retry middleware to handle recovery.
    """

    @wraps(parse_func)
    async def wrapper(self, response):
        try:
            async for item in parse_func(self, response):
                yield item
        except orjson.JSONDecodeError as e:
            self.logger.warning(f"Failed to decode JSON response in {parse_func.__name__}: {e}")
            raise
        except Exception as e:
            self.logger.warning(f"Error processing response in {parse_func.__name__}: {e}")
            raise

    return wrapper


def handle_pagination_parse_errors(parse_func):
    """
    Decorator for pagination that catches JSON errors and continues to next page.

    On JSON decode errors: logs warning with page source, then skips to next page
    using _create_pagination_request(). Re-raises other errors for retry middleware.
    """

    @wraps(parse_func)
    async def wrapper(self, response):
        try:
            async for item in parse_func(self, response):
                yield item
        except orjson.JSONDecodeError as e:
            # If total_pages is None, this is the first page - re-raise for retry
            total_pages = getattr(self, "total_pages", None)
            if total_pages is None:
                self.logger.error(
                    f"Failed to parse JSON on first page in {parse_func.__name__}: {e}"
                )
                self.logger.error(f"Page source:\n{response.text}\n")
                raise

            self.logger.warning(f"Failed to parse JSON response in {parse_func.__name__}: {e}")
            self.logger.warning(f"Page source:\n{response.text}\n")

            current_page = response.meta.get("page_no")
            if current_page is not None and hasattr(self, "_create_pagination_request"):
                next_request = self._create_pagination_request(current_page, total_pages)
                if next_request:
                    self.logger.warning(
                        f"Skipping page {current_page} due to parse error, continuing to next page"
                    )
                    yield next_request
            else:
                self.logger.warning(
                    "Cannot continue to next page: pagination metadata or method not available"
                )
        except Exception as e:
            self.logger.warning(f"Error processing response in {parse_func.__name__}: {e}")
            raise

    return wrapper
