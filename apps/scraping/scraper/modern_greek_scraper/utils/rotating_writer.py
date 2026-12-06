"""Zstandard-compressed rotating file writer."""

from pathlib import Path
from typing import IO

import zstandard as zstd

from modern_greek_scraper.pipelines.base import PipelinePathManager


class ZstdRotatingWriter:
    """
    Streaming zstandard writer that rotates to a new part file when the
    uncompressed bytes written exceed the rotation threshold.

    Files are named: {uuid}_part{NNN}.jsonl.zst

    Each part file is an independent zstd frame, so Spark can read the
    full set in parallel by globbing the directory.
    """

    def __init__(
        self,
        output_dir: str,
        file_uuid: str,
        file_type: str,
        run_date: str,
        rotate_threshold: int,
        compression_level: int,
    ) -> None:
        self.output_dir = output_dir
        self.file_uuid = file_uuid
        self.file_type = file_type
        self.run_date = run_date
        self.rotate_threshold = rotate_threshold
        self.compression_level = compression_level
        self.part = 0
        self._bytes_written = 0
        self._raw_file: IO[bytes] | None = None
        self._stream: IO[bytes] | None = None
        self._current_path: Path | None = None
        self.all_parts: list[Path] = []
        self._open_part()

    def _open_part(self) -> None:
        path = PipelinePathManager.get_file_path(
            self.output_dir,
            self.file_uuid,
            self.file_type,  # type: ignore[arg-type]
            self.run_date,
            self.part,
        )
        PipelinePathManager.ensure_path_exists(path.parent)
        self._raw_file = open(path, "wb")  # noqa: SIM115
        compressor = zstd.ZstdCompressor(level=self.compression_level)
        self._stream = compressor.stream_writer(self._raw_file, closefd=False)
        self._current_path = path
        self.all_parts.append(path)
        self._bytes_written = 0

    def write(self, data: str) -> None:
        assert self._stream is not None
        encoded = data.encode("utf-8")
        self._stream.write(encoded)
        self._bytes_written += len(encoded)
        if self._bytes_written >= self.rotate_threshold:
            self._rotate()

    def _rotate(self) -> None:
        self._close_current()
        self.part += 1
        self._open_part()

    def _close_current(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        if self._raw_file is not None:
            self._raw_file.close()
            self._raw_file = None

    def close(self) -> None:
        self._close_current()

    @property
    def current_path(self) -> Path | None:
        return self._current_path

    def relative_path(self, data_root: Path) -> str:
        """
        Return the current part file path relative to data_root.
        Used to store portable paths in DB records and sentinel files.
        """
        assert self._current_path is not None
        return str(self._current_path.relative_to(data_root))

    def all_relative_paths(self, data_root: Path) -> list[str]:
        """
        Return all part file paths relative to data_root.
        Used to list all parts in the sentinel file.
        """
        return [str(p.relative_to(data_root)) for p in self.all_parts]
