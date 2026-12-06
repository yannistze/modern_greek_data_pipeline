import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from corpus_lib.held_out import is_held_out


def download_corpus(
    repo_id: str, token: str, work_dir: Path, corpus_name: str, corpus_glob: str
) -> tuple[Path, list[Path], Path, list[Path]]:
    """
    Download a corpus's `*.txt.zst` parts from an HF dataset repo, splitting
    them into training (`corpus_dir`) and held-out eval (`held_out_dir`) sets.

    `corpus_name` is just a local folder name under `work_dir/data` — it need
    not match the repo's path layout. `corpus_glob` (passed to
    `snapshot_download`'s `allow_patterns`) may match files nested arbitrarily
    deep (e.g. one subtree per source/date); every match is flattened into
    `corpus_dir`/`held_out_dir`, with its relative path `__`-joined into the
    filename to avoid collisions across sources.

    Returns `(corpus_dir, part_paths, held_out_dir, held_out_part_paths)`.
    """
    corpus_dir = work_dir / "data" / corpus_name
    held_out_dir = work_dir / "data" / f"held_out_{corpus_name}"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    held_out_dir.mkdir(parents=True, exist_ok=True)

    download_dir = work_dir / "data" / f"_download_{corpus_name}"
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        token=token,
        local_dir=download_dir,
        allow_patterns=[corpus_glob],
    )

    part_paths = []
    held_out_part_paths = []
    for part_path in sorted(download_dir.rglob("*.txt.zst")):
        relative_path = part_path.relative_to(download_dir)
        flat_name = "__".join(relative_path.parts)
        if is_held_out(str(relative_path)):
            new_path = held_out_dir / flat_name
            shutil.move(str(part_path), str(new_path))
            held_out_part_paths.append(new_path)
        else:
            new_path = corpus_dir / flat_name
            shutil.move(str(part_path), str(new_path))
            part_paths.append(new_path)

    shutil.rmtree(download_dir)

    return corpus_dir, sorted(part_paths), held_out_dir, sorted(held_out_part_paths)
