"""File URL cache for download deduplication."""

from datetime import UTC, datetime, timedelta

from pypika import Parameter, PostgreSQLQuery
from pypika.functions import Now
from scrapy.utils.log import logger

from modern_greek_scraper.config.manager import ConfigManager
from modern_greek_scraper.db.base import Singleton
from modern_greek_scraper.db.connection import DatabaseManager
from modern_greek_scraper.db.decorators import handle_db_errors
from modern_greek_scraper.db.query_cache import BaseQueryCache

__all__ = ["FileURLCache"]


class _FileURLCacheQueryCache(BaseQueryCache):
    """Cached SQL query builder for file URL cache operations."""

    @staticmethod
    def check_url_exists(schema_name: str, table_name: str) -> str:
        """
        Build SELECT query to check if URL hash exists.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.from_(table)
                .select(table.last_checked)
                .where(table.url_hash == Parameter("$1"))
            )

        return BaseQueryCache._get_cached_query(
            "check_url_exists", schema_name, table_name, build_query
        )

    @staticmethod
    def upsert_url(schema_name: str, table_name: str) -> str:
        """
        Build INSERT ... ON CONFLICT UPDATE query.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.into(table)
                .columns("url_hash", "url", "spider_name")
                .insert(Parameter("$1"), Parameter("$2"), Parameter("$3"))
                .on_conflict("url_hash")
                .do_update("last_checked", Now())
            )

        return BaseQueryCache._get_cached_query("upsert_url", schema_name, table_name, build_query)

    @staticmethod
    def delete_url(schema_name: str, table_name: str) -> str:
        """
        Build DELETE query.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return PostgreSQLQuery.from_(table).delete().where(table.url_hash == Parameter("$1"))

        return BaseQueryCache._get_cached_query("delete_url", schema_name, table_name, build_query)


class FileURLCache(Singleton):
    """Manages file URL cache for download deduplication.

    Tracks URLs we've already downloaded to avoid re-downloading.
    Supports optional TTL to refresh data after configured period.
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
            logger.warning("FileURLCache already initialized")
            return

        # Initialize DatabaseManager first
        await DatabaseManager.initialize()

        # Load configuration
        config_manager = ConfigManager.get_instance()
        config_manager.load()
        config = config_manager.get_config()

        if config.database is None:
            raise ValueError("Database configuration is missing in config")

        cls._schema_name, cls._table_name = config.database.get_schema_and_table("url_cache")
        logger.info(f"FileURLCache initialized: {cls._schema_name}.{cls._table_name}")

    @classmethod
    def _get_schema_and_table(cls) -> tuple[str, str]:
        """
        Get schema and table names (internal use).
        """
        if cls._schema_name is None or cls._table_name is None:
            raise RuntimeError(
                "FileURLCache not initialized. Call FileURLCache.initialize() first."
            )
        return cls._schema_name, cls._table_name

    @classmethod
    @handle_db_errors(default=None)
    async def get_last_checked(cls, url_hash: bytes) -> datetime | None:
        """
        Get last_checked timestamp for URL hash.
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _FileURLCacheQueryCache.check_url_exists(schema_name, table_name)
        result = await DatabaseManager.fetchval(query, url_hash)
        if result is not None:
            logger.debug(
                f"Found URL in cache (hash: {url_hash.hex()[:16]}...), last_checked: {result}"
            )
        return result

    @classmethod
    @handle_db_errors(default=False)
    async def is_url_cached(cls, url_hash: bytes, ttl_days: int | None = None) -> bool:
        """
        Check if URL hash exists in cache.

        Args:
            url_hash: Blake3 hash of the URL
            ttl_days: Optional TTL in days. If provided, returns False if last_checked is older than TTL.
                     If None, checks only for existence (no expiration).

        Returns:
            True if URL is in cache and not expired, False otherwise
        """
        last_checked = await cls.get_last_checked(url_hash)

        if last_checked is None:
            return False

        # If no TTL specified, URL is cached (never expires)
        if ttl_days is None:
            return True

        # Check if last_checked is within TTL
        expiration_threshold = datetime.now(UTC) - timedelta(days=ttl_days)
        is_fresh = last_checked > expiration_threshold
        if not is_fresh:
            logger.debug(
                f"URL cache expired (hash: {url_hash.hex()[:16]}...), "
                f"last_checked: {last_checked}, TTL: {ttl_days} days"
            )
        return is_fresh

    @classmethod
    @handle_db_errors(default=False)
    async def add_url(cls, url_hash: bytes, url: str, spider_name: str) -> bool:
        """
        Add or update URL in cache (upsert).

        Args:
            url_hash: Blake3 hash of the URL
            url: Original URL string
            spider_name: Name of the spider that downloaded the URL

        Returns:
            True if successful, False on error
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _FileURLCacheQueryCache.upsert_url(schema_name, table_name)

        await DatabaseManager.execute(query, url_hash, url, spider_name)
        logger.debug(f"Added/updated URL in cache: {url[:50]}... (hash: {url_hash.hex()[:16]}...)")
        return True

    @classmethod
    @handle_db_errors(default=False)
    async def delete_url(cls, url_hash: bytes) -> bool:
        """
        Delete URL from cache.

        Args:
            url_hash: Blake3 hash of the URL

        Returns:
            True if successful, False on error
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _FileURLCacheQueryCache.delete_url(schema_name, table_name)
        await DatabaseManager.execute(query, url_hash)
        logger.debug(f"Deleted URL from cache (hash: {url_hash.hex()[:16]}...)")
        return True
