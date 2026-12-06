import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import zstandard as zstd
from tqdm.auto import tqdm


def _decompress_one(part_path: Path) -> Path:
    out_path = part_path.with_suffix("")  # foo.txt.zst -> foo.txt
    dctx = zstd.ZstdDecompressor()
    with part_path.open("rb") as in_f, out_path.open("wb") as out_f:
        dctx.copy_stream(in_f, out_f)
    part_path.unlink()
    return out_path


def decompress_corpus(corpus_dir: Path, max_workers: int | None = None) -> list[Path]:
    """
    Decompress every `*.txt.zst` part in `corpus_dir` in place, deleting each
    `.zst` once its `.txt` counterpart is written.

    One process per file (up to `max_workers`, default all CPUs) — SentencePiece's
    `input=` accepts a list of files directly, so there's no need to merge them.
    """
    part_paths = sorted(corpus_dir.glob("*.txt.zst"))
    max_workers = max_workers or os.cpu_count() or 1

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_decompress_one, part_path) for part_path in part_paths]
        return [
            future.result()
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Decompressing corpus", unit="file"
            )
        ]
