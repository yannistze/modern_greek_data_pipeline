"""Base spider for HuggingFace datasets streamed via the datasets library."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Generator
from typing import Any

import scrapy
from datasets import Features, load_dataset
from glom import Path as GlomPath
from glom import glom
from scrapy.exceptions import CloseSpider, DontCloseSpider

from modern_greek_scraper.constants import FIELD_SOURCE_URL_RAW, FIELD_SPLIT
from modern_greek_scraper.items import SchemaInferredItem
from modern_greek_scraper.pipelines import ensure_item_field
from modern_greek_scraper.spiders.base import BaseSpider

__all__ = ["HuggingFaceSpider"]

_HF_DATASET_BASE_URL = "https://huggingface.co/datasets"


class HuggingFaceSpider(BaseSpider):
    """
    Base spider that streams a HuggingFace dataset as Scrapy items.

    Records are yielded directly from start() via the datasets library
    (streaming=True) and flow through the normal Scrapy pipeline chain.

    Subclasses must set:
        - dataset_name       – HuggingFace dataset identifier
        - dataset_files_glob – Glob pattern selecting files within the repo
                                   (e.g. "data/*/el_meta/*.jsonl.zst")
        - dataset_features   – datasets.Features schema for the dataset.
        - parallel_shards    – Number of shards to process concurrently.
    """

    # HuggingFace dataset identifier
    dataset_name: str

    # Glob pattern(s) for selecting specific files within the dataset repo
    dataset_files_glob: str | list[str]

    # datasets.Features schema — defaults to None (inferred from data)
    dataset_features: Features | None = None

    # Number of shards to process concurrently
    parallel_shards: int = 6

    @classmethod
    def from_crawler(cls, crawler, *args, **kwargs):
        spider = super().from_crawler(crawler, *args, **kwargs)
        crawler.signals.connect(spider._on_idle, signal=scrapy.signals.spider_idle)
        return spider

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._streaming_done = False

        if not self.dataset_name:
            raise CloseSpider(
                f"Spider '{self.name}' must set 'dataset_name' to a HuggingFace dataset identifier"
            )

        if not self.dataset_files_glob:
            raise CloseSpider(
                f"Spider '{self.name}' must set 'dataset_files_glob' "
                f"to a glob pattern selecting files within the dataset repo"
            )

        self._dataset_url = f"{_HF_DATASET_BASE_URL}/{self.dataset_name}"

        globs = self.dataset_files_glob
        globs_display = ", ".join(globs) if isinstance(globs, list) else globs
        self.logger.info(f"HuggingFace dataset: {self.dataset_name} (files={globs_display})")

    # -------------------------------------------------------------------------
    # Overridable interface — subclasses may override this
    # -------------------------------------------------------------------------

    def parse_record(self, record: dict[str, Any]) -> dict[str, Any]:
        """
        Convert a raw dataset row to a plain dict for item creation.

        The default implementation passes the record through unchanged.
        Subclasses should override this to filter or rename fields.
        """
        return dict(record)

    # -------------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------------

    def _build_item(self, record: dict[str, Any]) -> scrapy.Item:
        """Build a Scrapy item from a raw record dict."""
        item = SchemaInferredItem.from_dict(self.parse_record(record))
        ensure_item_field(item, FIELD_SOURCE_URL_RAW)
        item[FIELD_SOURCE_URL_RAW] = glom(
            record, GlomPath("warc_headers", "warc-target-uri"), default=self._dataset_url
        )
        return item

    def _on_idle(self) -> None:
        """Prevent Scrapy from closing the spider while streaming is in progress."""
        if not self._streaming_done:
            raise DontCloseSpider

    def _stream_shard_sync(
        self,
        shard_idx: int,
        n_shards: int,
        split: str,
        shard: Any,
    ) -> Generator[tuple[scrapy.Item | None, bool]]:
        """
        Synchronously iterate one shard, yielding (item, corrupt) tuples.

        Yields (item, False) for each successfully parsed record and
        (None, True) once when the shard fails mid-read.
        """
        it = iter(shard)
        shard_records = 0
        while True:
            try:
                record = next(it, None)
            except Exception as e:
                self.logger.warning(
                    f"Corrupt shard {shard_idx}/{n_shards} in split='{split}' "
                    f"after {shard_records:,} records in shard "
                    f"({type(e).__name__}: {e})"
                )
                yield None, True
                break
            if record is None:
                break

            record = {**record, FIELD_SPLIT: split, "shard_idx": shard_idx, "n_shards": n_shards}
            yield self._build_item(record), False
            shard_records += 1

    def _make_shard_worker(self, shard_idx, ds, parallel_shards, split, queue, remaining, loop):
        """Return a callable that streams one shard and pushes items onto the shared queue."""

        def run():
            success = False
            try:
                shard = ds.shard(num_shards=parallel_shards, index=shard_idx)
                for item, corrupt in self._stream_shard_sync(
                    shard_idx, parallel_shards, split, shard
                ):
                    asyncio.run_coroutine_threadsafe(queue.put((item, corrupt)), loop).result()
                success = True
            except Exception as e:
                self.logger.error(
                    f"Shard worker {shard_idx}/{parallel_shards} failed ({type(e).__name__}: {e})"
                )
            finally:
                try:
                    if not success:
                        asyncio.run_coroutine_threadsafe(queue.put((None, True)), loop).result()
                    remaining[0] -= 1
                    if remaining[0] == 0:
                        asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()
                except Exception as e:
                    self.logger.error(f"Failed to signal shard {shard_idx}/{parallel_shards}: {e}")

        return run

    # -------------------------------------------------------------------------
    # Entry point
    # -------------------------------------------------------------------------

    async def start(self) -> AsyncGenerator[scrapy.Item]:
        """
        Stream all dataset records as Scrapy items, parallelized across shards.

        Each shard runs in a thread pool worker (asyncio.to_thread) so the sync
        HuggingFace iterator does not block the event loop.  Items are fed
        through a shared queue and yielded in arrival order.

        Each record is tagged with _split, shard_idx, and n_shards before
        being passed to parse_record(). start() stays alive until every shard
        is exhausted.
        """
        try:
            result = load_dataset(
                self.dataset_name,
                data_files=self.dataset_files_glob,
                streaming=True,
                trust_remote_code=False,
                features=self.dataset_features,
            )

            idx = 0
            corrupt_shards = 0

            for split, ds in result.items():
                n_shards = ds.n_shards
                self.logger.info(
                    f"Streaming split='{split}' | features={ds.features} | "
                    f"n_shards={n_shards} | parallel_shards={self.parallel_shards}"
                )

                concurrent_items = self.crawler.settings.getint("CONCURRENT_ITEMS")
                queue: asyncio.Queue[tuple[scrapy.Item | None, bool] | None] = asyncio.Queue(
                    maxsize=concurrent_items * 2
                )
                remaining = [self.parallel_shards]
                loop = asyncio.get_event_loop()

                tasks = [
                    asyncio.create_task(
                        asyncio.to_thread(
                            self._make_shard_worker(
                                i, ds, self.parallel_shards, split, queue, remaining, loop
                            )
                        )
                    )
                    for i in range(self.parallel_shards)
                ]

                while True:
                    entry = await queue.get()
                    if entry is None:
                        break
                    item, corrupt = entry
                    if corrupt:
                        corrupt_shards += 1
                        continue
                    yield item
                    idx += 1
                    if idx % 1000 == 0:
                        self.logger.info(f"Streamed {idx:,} records total (split='{split}')")

                await asyncio.gather(*tasks)

            self.logger.info(
                f"Finished streaming {idx:,} records from {self.dataset_name}"
                + (f" ({corrupt_shards} corrupt shards skipped)" if corrupt_shards else "")
            )
        finally:
            self._streaming_done = True
