"""Document storage operations for database persistence."""

import orjson
from pypika import Parameter, PostgreSQLQuery
from scrapy.utils.log import logger

from modern_greek_scraper.config.manager import ConfigManager
from modern_greek_scraper.db.base import Singleton
from modern_greek_scraper.db.connection import DatabaseManager
from modern_greek_scraper.db.decorators import handle_db_errors
from modern_greek_scraper.db.query_cache import BaseQueryCache

__all__ = ["DocumentStore"]


class _DocumentStoreQueryCache(BaseQueryCache):
    """Cached SQL query builder for document store operations."""

    @staticmethod
    def check_hash_exists(schema_name: str, table_name: str) -> str:
        """
        Build SELECT query to check if document hash exists.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.from_(table)
                .select(1)
                .where(table.document_hash == Parameter("$1"))
                .limit(1)
            )

        return BaseQueryCache._get_cached_query(
            "check_hash_exists", schema_name, table_name, build_query
        )

    @staticmethod
    def insert_document(schema_name: str, table_name: str) -> str:
        """
        Build INSERT query returning document ID.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.into(table)
                .columns(
                    "url",
                    "domain",
                    "spider_name",
                    "document_field",
                    "raw_file_path",
                    "processed_file_path",
                    "document_hash",
                    "metadata",
                )
                .insert(
                    Parameter("$1"),
                    Parameter("$2"),
                    Parameter("$3"),
                    Parameter("$4"),
                    Parameter("$5"),
                    Parameter("$6"),
                    Parameter("$7"),
                    Parameter("$8"),
                )
                .returning(table.id)
            )

        return BaseQueryCache._get_cached_query(
            "insert_document", schema_name, table_name, build_query
        )

    @staticmethod
    def update_document_paths(schema_name: str, table_name: str) -> str:
        """
        Build UPDATE query for document file paths.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return (
                PostgreSQLQuery.update(table)
                .set(table.raw_file_path, Parameter("$1"))
                .set(table.processed_file_path, Parameter("$2"))
                .where(table.id == Parameter("$3"))
            )

        return BaseQueryCache._get_cached_query(
            "update_document_paths", schema_name, table_name, build_query
        )

    @staticmethod
    def delete_document(schema_name: str, table_name: str) -> str:
        """
        Build DELETE query for document record.
        """

        def build_query(schema_name: str, table_name: str) -> str:
            table = BaseQueryCache._get_table(schema_name, table_name)
            return PostgreSQLQuery.from_(table).delete().where(table.id == Parameter("$1"))

        return BaseQueryCache._get_cached_query(
            "delete_document", schema_name, table_name, build_query
        )


class DocumentStore(Singleton):
    """Manages document storage operations in the database."""

    _schema_name: str | None = None
    _table_name: str | None = None

    @classmethod
    async def initialize(cls) -> None:
        """
        Initialize with database configuration from ConfigManager.

        Also initializes DatabaseManager if not already initialized.
        """
        if cls._schema_name is not None:
            logger.warning("DocumentStore already initialized")
            return

        # Initialize DatabaseManager first
        await DatabaseManager.initialize()

        # Load configuration
        config_manager = ConfigManager.get_instance()
        config_manager.load()
        app_config = config_manager.get_config()

        if app_config.database is None:
            raise ValueError("Database configuration is missing in config")

        cls._schema_name, cls._table_name = app_config.database.get_schema_and_table("docs")
        logger.info(f"DocumentStore initialized: {cls._schema_name}.{cls._table_name}")

    @classmethod
    def _get_schema_and_table(cls) -> tuple[str, str]:
        """
        Get schema and table names (internal use).
        """
        if cls._schema_name is None or cls._table_name is None:
            raise RuntimeError(
                "DocumentStore not initialized. Call DocumentStore.initialize() first."
            )
        return cls._schema_name, cls._table_name

    @classmethod
    @handle_db_errors(default=False)
    async def hash_exists(cls, document_hash_bytes: bytes) -> bool:
        """
        Check if document hash exists in database.
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _DocumentStoreQueryCache.check_hash_exists(schema_name, table_name)
        result = await DatabaseManager.fetchval(query, document_hash_bytes)
        return result is not None

    @classmethod
    @handle_db_errors(default=None)
    async def insert_with_conn(
        cls,
        conn,
        url: str | None,
        domain: str | None,
        spider_name: str | None,
        document_field: str | None,
        document_hash: bytes | None,
        metadata: dict,
        raw_file_path: str | None = None,
        processed_file_path: str | None = None,
    ) -> int | None:
        """
        Insert document record using an existing connection, return document ID.
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _DocumentStoreQueryCache.insert_document(schema_name, table_name)
        metadata_json = orjson.dumps(metadata).decode("utf-8")
        document_id = await conn.fetchval(
            query,
            url,
            domain,
            spider_name,
            document_field,
            raw_file_path,
            processed_file_path,
            document_hash,
            metadata_json,
        )
        if document_id is not None:
            logger.debug(
                f"Inserted document ID {document_id}, "
                f"hash {document_hash.hex() if document_hash else 'None'}"
            )
        return document_id

    @classmethod
    @handle_db_errors(default=None)
    async def insert(
        cls,
        url: str | None,
        domain: str | None,
        spider_name: str | None,
        document_field: str | None,
        document_hash: bytes | None,
        metadata: dict,
        raw_file_path: str | None = None,
        processed_file_path: str | None = None,
    ) -> int | None:
        """
        Insert document record, return document ID.
        """
        async with DatabaseManager.acquire() as conn:
            return await cls.insert_with_conn(
                conn,
                url=url,
                domain=domain,
                spider_name=spider_name,
                document_field=document_field,
                document_hash=document_hash,
                metadata=metadata,
                raw_file_path=raw_file_path,
                processed_file_path=processed_file_path,
            )

    @classmethod
    @handle_db_errors(default=False)
    async def update_paths_with_conn(
        cls, conn, document_id: int, raw_file_path: str, processed_file_path: str
    ) -> bool:
        """
        Update document file paths using an existing connection.
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _DocumentStoreQueryCache.update_document_paths(schema_name, table_name)
        await conn.execute(query, raw_file_path, processed_file_path, document_id)
        logger.debug(f"Updated paths for document ID {document_id}")
        return True

    @classmethod
    @handle_db_errors(default=False)
    async def update_paths(
        cls, document_id: int, raw_file_path: str, processed_file_path: str
    ) -> bool:
        """
        Update document record with file paths.
        """
        async with DatabaseManager.acquire() as conn:
            return await cls.update_paths_with_conn(
                conn, document_id, raw_file_path, processed_file_path
            )

    @classmethod
    @handle_db_errors(default=False)
    async def delete(cls, document_id: int) -> bool:
        """
        Delete document record (rollback operation).
        """
        schema_name, table_name = cls._get_schema_and_table()
        query = _DocumentStoreQueryCache.delete_document(schema_name, table_name)
        await DatabaseManager.execute(query, document_id)
        logger.debug(f"Deleted document ID {document_id} (rollback)")
        return True
