"""
Turn the indexed corpus into training batches, pool by pool, tokenizing on the fly.

Every pass visits all pieces of the index in a new random order. The stream of pieces over all passes is cut into
pools of about POOL_BYTES of text. A pool is tokenized, its lines are paired into examples as in Google BERT's
create_pretraining_data.py, and the examples are shuffled. Batches are cut from the pool in order and masked.

Everything random is seeded by position (pass, pool, example), never by GPU or worker, so any pool can be built
again and any batch read again, on any number of GPUs.
"""

import io
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import zstandard as zstd
from tokenizers import Tokenizer

from pretraining.index import BLOCK, documents, read_piece

MAX_LEN = 512
MAX_PREDICTIONS = 75  # as in GREEK-BERT's train_tf_bert.py (MAX_PREDICTIONS = 75), for 512 tokens
MASK_PROB = 0.15
SHORT_SEQ_PROB = 0.1
MAX_SEGMENT = (MAX_LEN - 3) // 2  # a line with more tokens is cut into segments of this size
TOKENIZE_LINES = 100_000  # lines handed to the tokenizer at once
READERS = 16  # pieces read at the same time


def plan_pools(lengths: list[int], passes: int, seed: int, pool_bytes: int) -> list[list[int]]:
    """The piece numbers of every pool, over all passes. Needs only the piece lengths, so it takes no time."""
    pools, pool, size = [], [], 0
    for epoch in range(passes):
        for i in np.random.default_rng([seed, epoch]).permutation(len(lengths)).tolist():
            pool.append(i)
            size += lengths[i]
            if size >= pool_bytes:
                pools.append(pool)
                pool, size = [], 0
    if pool:
        pools.append(pool)
    return pools


def load_tokenizer(tokenizer_dir: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def tokenize(tokenizer: Tokenizer, groups) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tokenize groups of documents (bytes, one line per text unit).

    Returns the token ids of everything as one array, where each segment (a line, or part of a very long one)
    starts in it, and the first segment of each document.
    """
    tokens, lengths, counts = [], [], []
    for group in groups:
        split = [document.decode().split("\n") for document in group]
        lines = list(chain.from_iterable(split))
        sizes = []
        for i in range(0, len(lines), TOKENIZE_LINES):
            batch = tokenizer.encode_batch_fast(
                lines[i : i + TOKENIZE_LINES], add_special_tokens=False
            )
            ids = [encoding.ids for encoding in batch]
            tokens.append(np.fromiter(chain.from_iterable(ids), np.int32))
            sizes.extend(map(len, ids))
        size = iter(sizes)
        for document in split:
            before = len(lengths)
            for _ in document:
                full, rest = divmod(next(size), MAX_SEGMENT)
                lengths.extend([MAX_SEGMENT] * full + ([rest] if rest else []))
            if len(lengths) > before:
                counts.append(len(lengths) - before)
    segments = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    firsts = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    return np.concatenate(tokens), segments, firsts


def make_examples(segments: np.ndarray, firsts: np.ndarray, rng: random.Random) -> np.ndarray:
    """
    Pair the lines of each document into rows `(a_from, a_to, b_from, b_to, random_next)` of token positions.

    As in Google's BERT, except that no line of a document is ever dropped: an example ends before it would
    overflow MAX_LEN, and the next one starts there. Only a borrowed (random) second half is cut.
    """
    limit = MAX_LEN - 3
    count = len(firsts) - 1
    examples = []
    for index in range(count):
        first, end = int(firsts[index]), int(firsts[index + 1])
        target = rng.randint(2, limit) if rng.random() < SHORT_SEQ_PROB else limit
        while first < end:
            # Segments [first, stop): up to the one that reaches the target, unless that one overflows.
            stop = min(int(np.searchsorted(segments, segments[first] + target)), end)
            if segments[stop] - segments[first] > limit:
                stop -= 1
            split = rng.randrange(first + 1, stop) if stop - first > 1 else stop
            a_from, a_to = segments[first], segments[split]
            random_next = stop - first == 1 or rng.random() < 0.5
            if random_next:
                for _ in range(10):
                    other = rng.randrange(count)
                    if other != index:
                        break
                start = rng.randrange(int(firsts[other]), int(firsts[other + 1]))
                b_from = segments[start]
                wanted = int(np.searchsorted(segments, b_from + target - (a_to - a_from)))
                b_stop = min(max(wanted, start + 1), int(firsts[other + 1]))
                b_to = min(segments[b_stop], b_from + limit - (a_to - a_from))
                first = split  # the lines after A go into the next example
            else:
                b_from, b_to = segments[split], segments[stop]
                first = stop
            examples.append((a_from, a_to, b_from, b_to, random_next))
    return np.array(examples, dtype=np.int64)


def build_pool(groups, tokenizer_dir: Path, key: list[int], folder: Path) -> None:
    """Tokenize, pair and shuffle groups of documents into `folder`, which appears only when complete."""
    tokens, segments, firsts = tokenize(load_tokenizer(tokenizer_dir), groups)
    examples = make_examples(segments, firsts, random.Random("/".join(map(str, key))))
    np.random.default_rng(key).shuffle(examples)
    temporary = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    np.save(temporary / "tokens.npy", tokens)
    np.save(temporary / "examples.npy", examples)
    temporary.rename(folder)


def build_from_pieces(pieces: list, tokenizer_dir: Path, key: list[int], folder: Path) -> None:
    """Build a pool from `(path, Piece)` pairs of the index."""
    with ThreadPoolExecutor(READERS) as readers:
        build_pool(
            readers.map(lambda piece: read_piece(*piece), pieces), tokenizer_dir, key, folder
        )


def build_from_files(
    paths: list[Path], size: int, tokenizer_dir: Path, key: list[int], folder: Path
) -> None:
    """Build a pool from the first documents of whole files, about `size` bytes of them (the evaluation set)."""
    found, total = [], 0
    for path in paths:
        with path.open("rb") as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
            for document, _ in documents(io.BufferedReader(stream, BLOCK)):
                found.append(document)
                total += len(document)
                if total >= size:
                    break
        if total >= size:
            break
    build_pool([found], tokenizer_dir, key, folder)


def load_pool(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    return np.load(folder / "tokens.npy", mmap_mode="r"), np.load(folder / "examples.npy")


def make_batch(
    pool: tuple, rows: range, key: list[int], tokenizer: Tokenizer
) -> dict[str, np.ndarray]:
    """The masked examples `rows` of a pool, as the arrays the model takes."""
    tokens, examples = pool
    cls_id, sep_id, mask_id, pad_id = (
        tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[MASK]", "[PAD]")
    )
    size = len(rows)
    batch = {
        "input_ids": np.full((size, MAX_LEN), pad_id, np.int64),
        "attention_mask": np.zeros((size, MAX_LEN), np.int64),
        "token_type_ids": np.zeros((size, MAX_LEN), np.int64),
        "mlm_positions": np.zeros((size, MAX_PREDICTIONS), np.int64),
        "mlm_labels": np.full((size, MAX_PREDICTIONS), -100, np.int64),
        "next_sentence": np.zeros(size, np.int64),  # 1 means B is from another document
    }
    for i, row in enumerate(rows):
        a_from, a_to, b_from, b_to, random_next = examples[row]
        ids = np.concatenate(
            ([cls_id], tokens[a_from:a_to], [sep_id], tokens[b_from:b_to], [sep_id])
        ).astype(np.int64)
        b_start, length = a_to - a_from + 2, len(ids)

        # Masking as in BERT: 15% of the tokens, at most 75; of those 80% [MASK], 10% random, 10% unchanged.
        rng = np.random.default_rng([*key, row])
        candidates = np.delete(np.arange(1, length - 1), b_start - 2)  # not [CLS] or the two [SEP]
        count = min(MAX_PREDICTIONS, max(1, round(length * MASK_PROB)), len(candidates))
        chosen = np.sort(rng.choice(candidates, count, replace=False))
        labels = ids[chosen]
        action = rng.random(count)
        ids[chosen[action < 0.8]] = mask_id
        swap = action >= 0.9
        ids[chosen[swap]] = rng.integers(tokenizer.get_vocab_size(), size=swap.sum())

        batch["input_ids"][i, :length] = ids
        batch["attention_mask"][i, :length] = 1
        batch["token_type_ids"][i, b_start:length] = 1
        batch["mlm_positions"][i, :count] = chosen
        batch["mlm_labels"][i, :count] = labels
        batch["next_sentence"][i] = random_next
    return batch
