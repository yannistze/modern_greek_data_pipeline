"""User agent rotation middleware."""

import random
from typing import Any

from scrapy.http import Request

from modern_greek_scraper.config import ConfigManager

__all__ = ["UserAgentMiddleware"]


class UserAgentMiddleware:
    """Rotates user agents randomly for each request."""

    def __init__(self):
        config_manager = ConfigManager.get_instance()
        config_manager.load()
        self.user_agents = config_manager.get_config().user_agents

    @classmethod
    def from_crawler(cls, crawler: Any) -> "UserAgentMiddleware":
        """
        Create middleware instance from crawler.
        """
        return cls()

    async def process_request(self, request: Request, spider: Any) -> None:
        """
        Set random user agent on request.
        """
        user_agent = random.choice(self.user_agents)
        request.headers["User-Agent"] = user_agent
        spider.logger.debug(f"Using User-Agent: {user_agent}")
