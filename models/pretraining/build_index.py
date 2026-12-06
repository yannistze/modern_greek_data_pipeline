"""
Index the bert_pretrain files in pieces and, optionally, upload the index.

A compressed file cannot be entered in the middle, so training reads it in pieces: it unpacks from the start,
skips to the piece and takes its documents. The corpus files themselves are only read.

No index is written unless each processing run has as many documents in its text files as rows in the
`normalized/` table they were written from.

Writes `<output-dir>/index.json`, by default in `<data-dir>/bert_pretrain_index/`: how the index was made
(`properties`) and, for each corpus file, its checksum, documents and pieces. While it runs, finished files are
kept in `index.partial.json`, so run the same command again after an interruption. A file is scanned again only
if it changed or the properties did. With `--upload`, the index also goes to
`bert_pretrain_index/` in the corpus repo, next to `bert_vocabulary_corpus/`, and the repo's history is
squashed into one commit, as after the notebooks' uploads. Squashing cannot be undone.

Environment: HF_CORPUS_REPO_ID and HF_TOKEN (the corpus repo; the token needs write access only for `--upload`).
run_build_index.sh takes them from the repo's .env.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import zstandard as zstd
from huggingface_hub import HfApi, RepoFile
from tqdm.auto import tqdm

# pretraining/lib/ links to the notebooks' Hub helpers, which import each other as `lib.*`.
sys.path.append(str(Path(__file__).resolve().parent))

from lib.hf_utils import hf_login, hf_repo_id, hf_squash_history, upload_files

from pretraining.index import (
    BLOCK,
    Piece,
    add_to_fingerprint,
    documents,
    find_files,
    new_fingerprint,
)

# Folder of the index, both under --data-dir and at the top of the corpus repo.
INDEX_DIR = "bert_pretrain_index"
# Only the plenary sessions are held out for evaluation. This differs from corpus_lib.held_out on purpose:
# that set, used for the tokenizer, also holds out the parliament laws, which BERT trains on.
EXCLUDE_SOURCE = "hellenic_parliament_plenary_sessions"
PIECE_BYTES = 100_000_000  # 100 MB of text
PARTIAL = "index.partial.json"  # the files done so far, until index.json is written


class HashedReader:
    """A file that takes the SHA-256 of what is read from it, so each file is read only once."""

    def __init__(self, raw: BinaryIO):
        self.raw, self.sha256 = raw, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self.raw.read(size)
        self.sha256.update(data)
        return data


def write_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def scan_file(path: Path, entry: dict) -> dict:
    """Cut one file into pieces and check it against Hugging Face."""
    pieces = []
    start = end = first = number = 0
    fingerprint = new_fingerprint()

    with path.open("rb") as raw:
        source = HashedReader(raw)
        with zstd.ZstdDecompressor().stream_reader(source, read_across_frames=True) as stream:  # type: ignore[arg-type]
            for document, end in documents(stream):
                add_to_fingerprint(fingerprint, document)
                number += 1
                if end - start >= PIECE_BYTES:
                    pieces.append(
                        Piece(start, end - start, first, number - first, fingerprint.hexdigest())
                    )
                    start, first, fingerprint = end, number, new_fingerprint()
            while source.read(BLOCK):
                pass
    if number > first:
        pieces.append(Piece(start, end - start, first, number - first, fingerprint.hexdigest()))

    if source.sha256.hexdigest() != entry["sha256"]:
        raise ValueError(f"{path} does not match the checksum on Hugging Face")
    return {**entry, "documents": number, "pieces": pieces}


def list_corpus(repo_id: str) -> list[dict]:
    """The files to index, with the size and checksum Hugging Face has for each."""
    tree = HfApi().list_repo_tree(repo_id, path_in_repo="data", recursive=True, repo_type="dataset")
    files = [
        {"path": f.path, "bytes": f.size, "sha256": f.lfs.sha256 if f.lfs else ""}
        for f in tree
        if isinstance(f, RepoFile)
        and f.path.endswith(".txt.zst")
        and "/bert_pretrain/" in f.path
        and f.path.split("/")[1] != EXCLUDE_SOURCE
    ]
    return sorted(files, key=lambda f: f["path"])


def read_done(output_dir: Path, properties: dict) -> dict[str, dict]:
    """Files already scanned with these properties, by path: by a finished run or an interrupted one."""
    done: dict[str, dict] = {}
    for path in (output_dir / "index.json", output_dir / PARTIAL):
        if path.exists():
            index = json.loads(path.read_text())
            if index.get("properties") == properties:
                done |= {entry["path"]: entry for entry in index["files"]}
    return done


def write_index(path: Path, properties: dict, entries: list[dict]) -> None:
    created = datetime.now(UTC).isoformat(timespec="seconds")
    index = {"created": created, "properties": properties, "files": entries}
    text = json.dumps(index, indent=2)
    # Each piece (offset, length, first document, documents, fingerprint) on one line.
    text = re.sub(
        r'\[\s+(\d+),\s+(\d+),\s+(\d+),\s+(\d+),\s+("\w+")\s+\]', r"[\1, \2, \3, \4, \5]", text
    )
    write_atomically(path, text.encode())


def count_rows(table: Path) -> int:
    """Rows of a Delta table, from its log alone."""
    files = {}
    for log in sorted((table / "_delta_log").glob("*.json")):
        for line in log.read_text().splitlines():
            action = json.loads(line)
            if added := action.get("add"):
                files[added["path"]] = json.loads(added["stats"])["numRecords"]
            elif removed := action.get("remove"):
                files.pop(removed["path"], None)
    return sum(files.values())


def check_counts(entries: list[dict], local: dict[str, list[Path]]) -> None:
    """Compare each run's documents in the text files with the rows of its normalized table."""
    found: Counter[Path] = Counter()
    for entry in entries:
        path = local[Path(entry["path"]).name][0]
        run_id = path.name.split("_bert_pretrain_")[0]
        found[path.parent.parent / "normalized" / run_id] += entry["documents"]

    missing = [table for table in found if not (table / "_delta_log").is_dir()]
    if missing:
        print(f"NOT CHECKED: {len(missing)} of {len(found)} runs have no normalized table here")
    wrong = [
        f"{table}: {rows:,} rows, {found[table]:,} documents in the text files"
        for table in found
        if table not in missing and (rows := count_rows(table)) != found[table]
    ]
    if wrong:
        raise SystemExit("Document counts differ; no index.json written.\n" + "\n".join(wrong))
    print(f"Document counts match the normalized tables for {len(found) - len(missing)} runs")


def build_index(repo_id: str, data_dir: Path, output_dir: Path) -> None:
    files = list_corpus(repo_id)
    local = find_files(data_dir)
    unclear = [f["path"] for f in files if len(local.get(Path(f["path"]).name, [])) != 1]
    if unclear:
        raise SystemExit(
            f"{len(unclear)} files are missing or found twice in {data_dir}: {unclear[:3]}"
        )

    properties = {
        "corpus": repo_id,
        "excluded_source": EXCLUDE_SOURCE,
        "piece_bytes": PIECE_BYTES,
        "fingerprint": "blake2b, 16 bytes, over the documents of a piece",
        "piece_fields": list(Piece._fields),
    }
    done = read_done(output_dir, properties)
    entries = {
        f["path"]: done[f["path"]]
        for f in files
        if f["path"] in done and done[f["path"]]["sha256"] == f["sha256"]
    }
    todo = [f for f in files if f["path"] not in entries]
    failed = []
    with (
        ProcessPoolExecutor() as pool,
        tqdm(total=len(todo), desc="Indexing corpus", unit="file") as bar,
    ):
        jobs = {pool.submit(scan_file, local[Path(f["path"]).name][0], f): f["path"] for f in todo}
        for job in as_completed(jobs):
            try:
                entries[jobs[job]] = job.result()
            except Exception as error:  # report it and go on with the other files
                failed.append(jobs[job])
                tqdm.write(f"FAILED {jobs[job]}: {error}")
            else:
                write_index(output_dir / PARTIAL, properties, list(entries.values()))
            bar.update(1)
    if failed:
        raise SystemExit(
            f"{len(failed)} files failed; no index.json written. Run again to retry them."
        )

    ordered = [entries[f["path"]] for f in files]
    check_counts(ordered, local)
    write_index(output_dir / "index.json", properties, ordered)
    (output_dir / PARTIAL).unlink(missing_ok=True)
    print(
        f"index.json: {len(ordered)} files, {sum(len(e['pieces']) for e in ordered):,} pieces, "
        f"{sum(e['documents'] for e in ordered):,} documents"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Folder holding the corpus files"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=f"Directory to write the index to (default: <data-dir>/{INDEX_DIR}/)",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Also upload it to the corpus repo and squash its history",
    )
    args = parser.parse_args()

    hf_login()
    repo_id = hf_repo_id()
    output_dir = args.output_dir or args.data_dir / INDEX_DIR
    build_index(repo_id, args.data_dir, output_dir)
    if args.upload:
        pairs = [(output_dir / "index.json", f"{INDEX_DIR}/index.json")]
        upload_files(repo_id, pairs, private=True)  # private only matters if the repo is new
        hf_squash_history(repo_id, private=True)  # not reached if the upload failed
