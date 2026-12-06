"""Pagination checkpoint tracking for resumable scraping."""

from pypika import Parameter, PostgreSQLQuery, Table
from pypika.functions import Now
from scrapy.utils.log import logger

from modern_greek_scraper.config.manager import ConfigManager
from modern_greek_scraper.db.base import Singleton
from modern_greek_scraper.db.connection import DatabaseManager
from modern_greek_scraper.db.decorators import handle_db_errors
from modern_greek_scraper.db.query_cache import BaseQueryCache

__all__ = ["PaginationCheckpoint"]


class _PaginationCheckpointQueryCache(BaseQueryCache):
    """Cached SQL query builder for pagination checkpoint operations."""

    @staticmethod
    def select_last_page(schema_name: str, table_name: str) -> str:
        """
        Build SELECT last_page, page_size query.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.from_(table)
                .select(table.last_page, table.page_size)
                .where(table.url == Parameter("$1"))
            )

        return BaseQueryCache._get_cached_query(
            "select_last_page", schema_name, table_name, build_query
        )

    @staticmethod
    def upsert_checkpoint(schema_name: str, table_name: str) -> str:
        """
        Build INSERT ... ON CONFLICT UPDATE query.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            excluded = Table("excluded")
            return (
                PostgreSQLQuery.into(table)
                .columns("url", "spider_name", "last_page", "page_size")
                .insert(Parameter("$1"), Parameter("$2"), Parameter("$3"), Parameter("$4"))
                .on_conflict("url")
                .do_update("last_page", excluded.last_page)
                .do_update("page_size", excluded.page_size)
                .do_update("updated_at", Now())
            )

        return BaseQueryCache._get_cached_query(
            "upsert_checkpoint", schema_name, table_name, build_query
        )

    @staticmethod
    def delete_checkpoint(schema_name: str, table_name: str) -> str:
        """
        Build DELETE query.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return PostgreSQLQuery.from_(table).delete().where(table.url == Parameter("$1"))

        return BaseQueryCache._get_cached_query(
            "delete_checkpoint", schema_name, table_name, build_query
        )


class PaginationCheckpoint(Singleton):
    """Manages pagination checkpoints for resumable scraping.

    Tracks last successfully scraped page per URL to enable resuming.
    """

    _schema_name: str | None = None
    _table_name: str | None = None

    @classmethod
    async def initialize(cls) -> None:
        """
        Initialize with database configuration from ConfigManager.

        Also initializes DatabaseManager if not already initialized.
        """
        if cls._schema_name is not None:
            logger.warning("PaginationCheckpoint already initialized")
            return

        # Initialize DatabaseManager first
        await DatabaseManager.initialize()

        # Load configuration
        config_manager = ConfigManager.get_instance()
        config_manager.load()
        config = config_manager.get_config()

        if config.database is None:
            raise ValueError("Database configuration is missing in config")

        cls._schema_name, cls._table_name = config.database.get_schema_and_table("pagination")
        logger.info(f"PaginationCheckpoint initialized: {cls._schema_name}.{cls._table_name}")

    @classmethod
    def _get_schema_and_table(cls) -> tuple[str, str]:
        """
        Get schema and table names (internal use).
        """
        if cls._schema_name is None or cls._table_name is None:
            raise RuntimeError(
                "PaginationCheckpoint not initialized. Call PaginationCheckpoint.initialize() first."
            )
        return cls._schema_name, cls._table_name

    @classmethod
    @handle_db_errors(default=None)
    async def get_last_page(cls, url: str, page_size: int) -> int | None:
        """
        Get last successfully scraped page for URL.

        Returns None if no checkpoint exists or if the stored page_size differs
        from the current page_size (invalidating the checkpoint).
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _PaginationCheckpointQueryCache.select_last_page(schema_name, table_name)
        result = await DatabaseManager.fetchrow(query, url)
        if result is None:
            return None
        if result["page_size"] != page_size:
            logger.warning(
                f"Checkpoint page_size mismatch for {url}: "
                f"stored={result['page_size']}, current={page_size}. Starting from scratch."
            )
            return None
        logger.debug(f"Found checkpoint for {url}: page {result['last_page']}")
        return result["last_page"]

    @classmethod
    @handle_db_errors(default=False)
    async def update_last_page(cls, url: str, spider_name: str, page: int, page_size: int) -> bool:
        """
        Update last successfully scraped page (upsert).
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _PaginationCheckpointQueryCache.upsert_checkpoint(schema_name, table_name)
        await DatabaseManager.execute(query, url, spider_name, page, page_size)
        logger.debug(f"Updated checkpoint for {url}: page {page} (page_size={page_size})")
        return True

    @classmethod
    @handle_db_errors(default=False)
    async def delete_checkpoint(cls, url: str) -> bool:
        """
        Delete checkpoint for URL.
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _PaginationCheckpointQueryCache.delete_checkpoint(schema_name, table_name)
        await DatabaseManager.execute(query, url)
        logger.debug(f"Deleted checkpoint for {url}")
        return True
