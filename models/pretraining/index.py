"""
How the corpus files are cut into pieces, and how a piece is read back.

build_index.py and the training loader both use this, so they cannot disagree on what a document is or
whether a piece is the one that was indexed.
"""

import hashlib
import io
import json
from pathlib import Path
from typing import NamedTuple

import zstandard as zstd

BLOCK = 16 << 20  # bytes read at once


class Piece(NamedTuple):
    offset: int  # where it starts in the unpacked text, in bytes
    length: int  # bytes
    first_document: int  # number of its first document within the file
    documents: int
    fingerprint: str  # of its documents


def documents(stream):
    """
    Yield `(document, end)` from unpacked text; `end` is the offset just past the document.

    Documents are separated by blank lines and each line is one text unit. They are never cut: a piece is as
    long as it must be to hold a whole document.
    """
    data, base, start, searched, more = bytearray(), 0, 0, 0, True
    while True:
        blank = data.find(b"\n\n", searched)
        if blank >= 0:
            end, after = blank, blank + 2
        elif more:
            block = stream.read(BLOCK)
            more = bool(block)
            del data[:start]
            base, start = base + start, 0
            searched = max(len(data) - 1, 0)  # a blank line may begin in the last byte already held
            data += block
            continue
        elif start < len(data):
            end = after = len(data)
        else:
            return
        if document := bytes(data[start:end]).strip(b"\n"):
            yield document, base + after
        start = searched = after


def find_files(data_dir: Path) -> dict[str, list[Path]]:
    """Corpus files by name: a local copy's date folders can differ from those on Hugging Face."""
    found: dict[str, list[Path]] = {}
    for path in data_dir.glob("**/bert_pretrain/*.txt.zst"):  # as SHARD_GLOB in the notebooks
        found.setdefault(path.name, []).append(path)
    return found


def new_fingerprint():
    return hashlib.blake2b(digest_size=16)


def add_to_fingerprint(fingerprint, document: bytes) -> None:
    fingerprint.update(document)
    fingerprint.update(b"\n\n")


def load_index(index_dir: Path, data_dir: Path) -> list[tuple[Path, Piece]]:
    """Return every `(local file, piece)`, in a fixed order."""
    index = json.loads((index_dir / "index.json").read_text())
    found = find_files(data_dir)
    return [
        (found[Path(entry["path"]).name][0], Piece(*row))
        for entry in index["files"]
        for row in entry["pieces"]
    ]


def read_piece(path: Path, piece: Piece) -> list[bytes]:
    """
    Return the documents of one piece.

    Raises `ValueError` if the piece is not exactly the one that was indexed.
    """
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as raw, dctx.stream_reader(raw, read_across_frames=True) as stream:
        stream.seek(piece.offset)  # unpacks and throws away everything before the piece
        data = bytearray()
        while len(data) < piece.length and (block := stream.read(piece.length - len(data))):
            data += block

    found, fingerprint = [], new_fingerprint()
    for document, _ in documents(io.BytesIO(data)):
        add_to_fingerprint(fingerprint, document)
        found.append(document)
    if len(found) != piece.documents or fingerprint.hexdigest() != piece.fingerprint:
        raise ValueError(f"{path}: the piece at {piece.offset} differs from the index")
    return found
