"""PostgreSQL connection pool manager."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from scrapy.utils.log import logger

from modern_greek_scraper.config.manager import ConfigManager
from modern_greek_scraper.db.base import Singleton

__all__ = ["DatabaseManager"]


class DatabaseManager(Singleton):
    """Singleton PostgreSQL connection pool manager for async operations."""

    _pool: asyncpg.Pool | None = None
    _init_lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    async def initialize(cls) -> None:
        """
        Initialize connection pool with configuration.

        Thread-safe initialization with async lock to prevent race conditions.
        Loads database configuration from ConfigManager and creates the connection pool.

        Raises:
            ValueError: If database configuration is missing.
            asyncio.TimeoutError: If initialization takes longer than command_timeout.
        """
        async with cls._init_lock:
            if cls._pool is not None:
                logger.warning("Database pool already initialized, skipping")
                return

            # Get database config from ConfigManager
            config_manager = ConfigManager.get_instance()
            app_config = config_manager.get_config()

            if app_config.database is None:
                raise ValueError("Database configuration is missing in config")

            config = app_config.database

            try:
                logger.info(
                    f"Initializing database pool: {config.host}:{config.port}/{config.db} "
                    f"(min={config.min_connections}, max={config.max_connections}, "
                    f"timeout={config.command_timeout_secs}s)"
                )

                cls._pool = await asyncio.wait_for(
                    asyncpg.create_pool(
                        host=config.host,
                        port=config.port,
                        database=config.db,
                        user=config.user,
                        password=config.password,
                        min_size=config.min_connections,
                        max_size=config.max_connections,
                        command_timeout=config.command_timeout_secs,
                        max_inactive_connection_lifetime=config.connection_max_age_secs,
                    ),
                    timeout=config.command_timeout_secs,
                )
                logger.info(
                    f"Database pool initialized successfully: {config.host}:{config.port}/{config.db}"
                )
            except TimeoutError:
                logger.error(
                    f"Database pool initialization timed out after {config.command_timeout_secs}s"
                )
                raise
            except Exception as e:
                logger.error(
                    f"Failed to initialize database pool: {type(e).__name__}: {e}",
                    exc_info=True,
                )
                raise

    @classmethod
    async def close(cls) -> None:
        """
        Close connection pool.
        """
        if cls._pool is not None:
            await cls._pool.close()
            cls._pool = None
            logger.info("Database pool closed")

    @classmethod
    def get_pool(cls) -> asyncpg.Pool:
        """
        Get connection pool.
        """
        if cls._pool is None:
            raise RuntimeError(
                "Database pool not initialized. Call DatabaseManager.initialize() first."
            )
        return cls._pool

    @classmethod
    @asynccontextmanager
    async def acquire(cls):
        """
        Acquire a raw connection from the pool for multi-statement transactions.

        Usage:
            async with DatabaseManager.acquire() as conn:
                async with conn.transaction():
                    await conn.fetchval(query1, ...)
                    await conn.execute(query2, ...)
        """
        pool = cls.get_pool()
        async with pool.acquire() as conn:
            yield conn

    @classmethod
    async def execute(cls, query: str, *args) -> str:
        """
        Execute query without returning results.
        """
        pool = cls.get_pool()
        async with pool.acquire() as conn:
            return await conn.execute(query, *args)

    @classmethod
    async def fetch(cls, query: str, *args) -> list:
        """
        Execute query and fetch all results.
        """
        pool = cls.get_pool()
        async with pool.acquire() as conn:
            return await conn.fetch(query, *args)

    @classmethod
    async def fetchrow(cls, query: str, *args) -> asyncpg.Record | None:
        """
        Execute query and fetch single row.
        """
        pool = cls.get_pool()
        async with pool.acquire() as conn:
            return await conn.fetchrow(query, *args)

    @classmethod
    async def fetchval(cls, query: str, *args) -> Any:
        """
        Execute query and fetch single value.
        """
        pool = cls.get_pool()
        async with pool.acquire() as conn:
            return await conn.fetchval(query, *args)
