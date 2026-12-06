"""Database configuration models."""

from pydantic import BaseModel, Field, field_validator


class DatabaseConfig(BaseModel):
    """PostgreSQL database configuration.

    Attributes:
        host: Database host
        port: Database port
        db: Database name
        user: Database user (supports env var expansion)
        password: Database password (supports env var expansion)
        min_connections: Minimum number of connections in the pool
        max_connections: Maximum number of connections in the pool
        db_schema: Database schema name
        db_tables: Table name mappings
        command_timeout_secs: Timeout for database commands in seconds
        statement_timeout_ms: Timeout for SQL statements in milliseconds
        connection_max_age_secs: Maximum age of connections in seconds (for recycling)
    """

    host: str = Field(description="Database host")
    port: int = Field(description="Database port")
    db: str = Field(description="Database name")
    user: str = Field(description="Database user")
    password: str = Field(description="Database password")
    min_connections: int = Field(ge=1, description="Minimum pool connections")
    max_connections: int = Field(ge=1, description="Maximum pool connections")
    db_schema: str = Field(description="Database schema name")
    db_tables: dict[str, str] = Field(description="Table name mappings")
    command_timeout_secs: int = Field(gt=0, description="Command timeout in seconds")
    statement_timeout_ms: int = Field(gt=0, description="Statement timeout in milliseconds")
    connection_max_age_secs: int = Field(gt=0, description="Max connection age in seconds")

    @field_validator("max_connections")
    @classmethod
    def validate_max_connections(cls, v, info):
        """
        Ensure max_connections >= min_connections.
        """
        if "min_connections" in info.data and v < info.data["min_connections"]:
            raise ValueError(
                f"max_connections ({v}) must be >= min_connections ({info.data['min_connections']})"
            )
        return v

    def get_qualified_table_name(self, table_key: str) -> str:
        """
        Get fully qualified table name for use in SQL queries.

        Args:
            table_key: Key in db_tables mapping

        Returns:
            Fully qualified table name (schema.table)
            Note: Database name is NOT included as it's already set in the connection

        Raises:
            KeyError: If table_key is not found in db_tables
        """
        if table_key not in self.db_tables:
            raise KeyError(f"Table key '{table_key}' not found in db_tables")
        return f"{self.db_schema}.{self.db_tables[table_key]}"

    def get_schema_and_table(self, table_key: str) -> tuple[str, str]:
        """
        Get schema and table name separately.

        Args:
            table_key: Key in db_tables mapping

        Returns:
            Tuple of (schema_name, table_name)

        Raises:
            KeyError: If table_key is not found in db_tables
        """
        if table_key not in self.db_tables:
            raise KeyError(f"Table key '{table_key}' not found in db_tables")
        return (self.db_schema, self.db_tables[table_key])
