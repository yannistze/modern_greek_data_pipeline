"""Size of the Modern Greek (el) data in the Community-OSCAR Hugging Face dataset."""

import collections
import json
import os
import time
import urllib.error
import urllib.request

TREE_URL = "https://huggingface.co/api/datasets/oscar-corpus/community-oscar/tree/main"
EL_DIRECTORIES = (
    "el",
    "el_meta",
)  # raw text (2023-40, 2024-10) and metadata+text (all other weeks)


def get_tree(path: str) -> list[dict]:
    """List a directory of the dataset repo. Requires the HF_TOKEN environment variable."""
    request = urllib.request.Request(
        f"{TREE_URL}/{path}", headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
    )
    with urllib.request.urlopen(request) as response:
        tree: list[dict] = json.loads(response.read())
        return tree


def get_tree_with_retry(path: str, attempts: int = 3) -> list[dict]:
    """get_tree, retrying with exponential backoff on HTTP 502."""
    for attempt in range(attempts):
        try:
            return get_tree(path)
        except urllib.error.HTTPError as e:
            if e.code != 502 or attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise ValueError(f"attempts must be at least 1, got {attempts}")


def fetch_el_size_by_year() -> tuple[dict[str, int], dict[str, int]]:
    """Return ({year: compressed bytes}, {year: file count}) of all el .zst files.

    Sizes are the LFS file sizes of the compressed .zst files.
    """
    weeks = [
        entry["path"].split("/")[-1] for entry in get_tree("data") if entry["type"] == "directory"
    ]
    print(f"Found {len(weeks)} crawl weeks: {weeks[0]} .. {weeks[-1]}")

    year_bytes: dict[str, int] = collections.defaultdict(int)
    year_files: dict[str, int] = collections.defaultdict(int)

    for week in weeks:
        year = week[:4]
        try:
            entries = get_tree_with_retry(f"data/{week}")
        except Exception as e:
            print(f"  {week}: {e}")
            continue

        for entry in entries:
            name = entry["path"].split("/")[-1]
            if entry["type"] != "directory" or name not in EL_DIRECTORIES:
                continue
            try:
                for file in get_tree_with_retry(f"data/{week}/{name}"):
                    if file["path"].endswith(".zst"):
                        year_bytes[year] += file.get("lfs", {}).get("size") or file.get("size", 0)
                        year_files[year] += 1
            except Exception as e:
                print(f"  {week}/{name}: {e}")
        time.sleep(0.05)

    return dict(year_bytes), dict(year_files)
