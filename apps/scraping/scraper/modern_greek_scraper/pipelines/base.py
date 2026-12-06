"""Base pipeline classes and utilities."""

from pathlib import Path
from typing import Literal

import scrapy
from scrapy import Spider, signals
from scrapy.crawler import Crawler

from modern_greek_scraper.constants import (
    DIR_FILES,
    DIR_PROCESSED,
    DIR_RAW,
    FILE_EXT_JSONL,
    FILE_EXT_JSONL_ZST,
    SENTINEL_SUFFIX,
)
from modern_greek_scraper.db import DatabaseManager, DocumentStore, FileURLCache

FileType = Literal["raw", "processed"]


class PipelinePathManager:
    """
    Path management for pipeline files.

    Structure: data/{spider_name}/{file_type}/{date}/{uuid}.jsonl
    - output_dir: data/{spider_name}
    - Sentinel files: processed/{date}/{uuid}_sentinel.jsonl
    """

    @staticmethod
    def get_file_path(
        output_dir: str, file_uuid: str, file_type: FileType, run_date: str, part: int = 0
    ) -> Path:
        """
        Get file path: {spider_name}/{file_type}/{date}/{uuid}_part{NNN}.jsonl.gz.
        """
        part_suffix = f"_part{part:03d}"
        return (
            Path(output_dir)
            / file_type
            / run_date
            / f"{file_uuid}{part_suffix}{FILE_EXT_JSONL_ZST}"
        )

    @staticmethod
    def get_sentinel_file_path(output_dir: str, file_uuid: str, run_date: str) -> Path:
        """
        Get sentinel file path: {spider_name}/processed/{date}/{uuid}_sentinel.jsonl.
        """
        return (
            Path(output_dir)
            / DIR_PROCESSED
            / run_date
            / f"{file_uuid}{SENTINEL_SUFFIX}{FILE_EXT_JSONL}"
        )

    @staticmethod
    def build_document_file_path(field: str, filename: str, run_date: str) -> str:
        """
        Build document path (relative to FILES_STORE): raw/{date}/files/{field}/{filename}.
        """
        return f"{DIR_RAW}/{run_date}/{DIR_FILES}/{field}/{filename}"

    @staticmethod
    def get_data_root(output_dir: str) -> Path:
        """
        Get data root directory: data/.
        """
        return Path(output_dir).parent

    @staticmethod
    def ensure_path_exists(path: Path) -> None:
        """
        Ensure directory exists, creating parents as needed.
        """
        path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_relative_file_path(
        output_dir: str, file_uuid: str, file_type: FileType, run_date: str, part: int = 0
    ) -> str:
        """
        Get relative file path from data root: {spider_name}/{file_type}/{date}/{uuid}_part{NNN}.jsonl.gz.
        """
        data_root = PipelinePathManager.get_data_root(output_dir)
        file_path = PipelinePathManager.get_file_path(
            output_dir, file_uuid, file_type, run_date, part
        )
        return str(file_path.relative_to(data_root))


def ensure_item_field(item: scrapy.Item, field_name: str | list[str]) -> None:
    """
    Add field(s) to item if not already present.
    """
    fields = field_name if isinstance(field_name, list) else [field_name]
    for name in fields:
        if name not in item.fields:
            item.fields[name] = scrapy.Field()


class StatsTrackingMixin:
    """Mixin to add stats tracking capabilities to pipelines."""

    stats = None

    def _inc_stat(self, stat_name: str, count: int = 1) -> None:
        """
        Increment stat value.
        """
        if self.stats:
            self.stats.inc_value(stat_name, count)

    def _set_stat(self, stat_name: str, value: int) -> None:
        """
        Set stat value.
        """
        if self.stats:
            self.stats.set_value(stat_name, value)


class BasePipeline(StatsTrackingMixin):
    """
    Base pipeline with stats tracking and database initialization.

    Override _create_instance() for custom initialization.
    Database is initialized via Scrapy signals for proper async handling.
    """

    # Shared across all instances so DB is initialized and logged only once per spider run.
    _db_initialized: bool = False

    @classmethod
    def from_crawler(cls, crawler: Crawler, *args, **kwargs) -> "BasePipeline":
        """
        Create pipeline from crawler and attach stats collector and signals.
        """
        pipeline = cls._create_instance(crawler, *args, **kwargs)
        pipeline.stats = crawler.stats

        # Connect to spider_opened and spider_closed signals for DB lifecycle
        crawler.signals.connect(pipeline._initialize_database, signal=signals.spider_opened)
        crawler.signals.connect(pipeline._close_database, signal=signals.spider_closed)

        return pipeline

    @classmethod
    def _create_instance(cls, crawler: Crawler, *args, **kwargs) -> "BasePipeline":
        """
        Create pipeline instance. Override for custom initialization logic.
        """
        return cls()

    def __init__(self) -> None:
        self.stats = None

    async def _initialize_database(self, spider: Spider) -> None:
        """
        Initialize database connections when spider opens (via signal).

        This is called automatically by Scrapy signals.
        DatabaseManager.initialize() handles thread-safety with its own async lock.
        """
        if not BasePipeline._db_initialized:
            await DocumentStore.initialize()
            await FileURLCache.initialize()
            spider.logger.info("Database initialized")
            BasePipeline._db_initialized = True

    async def _close_database(self, spider: Spider) -> None:
        """
        Close database connections when spider closes (via signal).

        This is called automatically by Scrapy signals.
        """
        if BasePipeline._db_initialized:
            await DatabaseManager.close()
            spider.logger.info("Database connection closed")
            BasePipeline._db_initialized = False
