"""
Vocabulary-selection analysis (dissertation Section 3.5.3, "Vocabulary Selection").

One script holds every computation behind the comparison of the candidate vocabularies with the released GREEK-BERT
vocabulary. Running it runs the whole matrix, with the settings below, in this order:

    fragmentation   held-out fragmentation of every vocabulary, on the 455-document sample and on the complete sources
    benchmarks      the same measures on UD Greek-GDT and XNLI Greek, with paired bootstrap intervals
    profile         sparse and unused pieces and embedding size of each vocabulary
    micro_sign      the micro sign against the Greek letter mu: counts in the stratified corpus, a character profile of
                    the training slice, and the pieces of each vocabulary that contain the micro sign
    report          prints Table 12 and every other number quoted in the section from the files written above

Usage (run from the repository root; it reads the runtime folder and the corpus folders and never writes to them):

    uv run --project scripts python scripts/vocab_selection_analysis.py

The script takes no arguments and always runs the whole matrix, so that every result file comes from one run. Its
settings are the constants below: every vocabulary of the runtime folder (`MODELS_RUNTIME_DIR`, one sub-folder per
trained vocabulary holding `vocab.txt` and `run_config.json`, written by run_tokenizer_matrix.py) plus the released
GREEK-BERT vocabulary (`nlpaueb/bert-base-greek-uncased-v1`, 35,000 pieces, pinned to a revision) as the reference,
2,000 bootstrap resamples with seed 42, and a 300 MB slice and a threshold of 100 occurrences for the profile (which
covers the runs trained on 250,000 documents and on the full corpus). Everything the analysis writes or downloads goes
to `VOCAB_SELECTION_DIR` (`vocab_selection/` beside the runtime folder), created on first use: the result files, the
report and the downloaded UD, XNLI and GREEK-BERT files, kept there as the record of the inputs. The charts read the
result files from there. (`micro_sign`
decompresses all 124 parts of the stratified corpus, about 107 GB of text, with up to 8 processes.)

------------------------------------------------------------------------------------------------------------------------
What is measured
------------------------------------------------------------------------------------------------------------------------
Every vocabulary is scored as a BERT model would use it: `BertTokenizer(vocab.txt, do_lower_case=True,
strip_accents=True)`, that is BERT's basic tokenizer (clean-up, lowercasing, accent stripping, punctuation splitting)
followed by greedy longest-match-first WordPiece. A word that cannot be segmented becomes a single `[UNK]`. All
vocabularies, including GREEK-BERT, use exactly this tokenizer.

A *unit* is a whitespace-delimited word of the text (the corpus is already lowercased, accent-stripped and punctuation
padded with spaces). For each vocabulary:

  * subword tokens per unit (fragmentation) = tokens / units. Lower means less subdivision. (Output field
    `tokens_per_word`; the field names say "word" for historical reasons, the quantity is per unit.)
  * complete-unit representation = share of units represented by exactly one token that is not `[UNK]`
    (`whole_unit_share`).
  * [UNK] token share = `[UNK]` tokens / all tokens (`unk_rate`).

Because BERT tokenizes each whitespace unit independently, the text is reduced once to unit frequencies and each
vocabulary segments only the distinct units. The result is identical to segmenting every document and it makes the
complete sources (370.6 million units) cheap to score.

------------------------------------------------------------------------------------------------------------------------
Data
------------------------------------------------------------------------------------------------------------------------
Held-out text (`fragmentation`, and the held-out rows of `benchmarks`): the Hellenic Parliament Laws and Plenary
Sessions, which are excluded from vocabulary training.
  * the stratified held-out sample, 455 documents (240 Laws and 215 Plenary Sessions), step `fragmentation`;
  * the complete sources, the `bert_pretrain` shards of both (6,455 and 4,131 documents), step `fragmentation`.
Documents are separated by a blank line.

The micro sign (U+00B5) occurs in some Laws where the Greek letter mu (U+03BC) belongs, and GREEK-BERT has no piece for
it (its SentencePiece normalization maps it to mu, the BERT tokenizer does not). Every `fragmentation` pass therefore
writes two variants of each file: the text as it is, and the text with U+00B5 mapped to U+03BC (suffix
`_micro_mapped`). The mapped variant is the fair comparison. Besides the counts, each result holds
`num_unk_in_micro_sign_units`, the `[UNK]` tokens that fall in units containing the micro sign.

UD Greek-GDT dev and XNLI Greek dev (`benchmarks`): the two downstream resources used to evaluate GREEK-BERT
(Koutsikakis et al., 2020), downloaded once into `data/` of that folder from pinned
sources (UD from GitHub, XNLI from the Hugging Face Hub) and checked against a checksum, so that the inputs of every
result stay on disk.
  * UD: surface tokens of every sentence of `el_gdt-ud-dev.conllu` (UD_Greek-GDT, release 2.17, 403 sentences; a
    multiword token counts once), lowercased and accent-stripped like the corpus. The punctuation is already
    separated in the treebank.
  * XNLI: premise and hypothesis of every pair of the Greek validation split (2,490 pairs, 4,980 sentences),
    lowercased, accent-stripped and punctuation-padded like the corpus.
  * held-out sample: the 455 documents above, micro sign mapped.
These texts were not used to train or select any vocabulary.

Vocabulary-training text (`profile`): the first 300 MB (`SLICE_MEGABYTES`) of `sampled_corpus_250000.txt`, the
250,000-document sample written by run_tokenizer_matrix.py, about 36 million tokens. The same slice is used for every
vocabulary.

------------------------------------------------------------------------------------------------------------------------
Statistics
------------------------------------------------------------------------------------------------------------------------
`benchmarks` resamples whole documents (sentences for UD and XNLI, documents for the held-out sample) with replacement,
2,000 times (`RESAMPLES`, seed `SEED` = 42). The same resampled documents are used for every vocabulary of a data set, so each
comparison is paired. A comparison reports the percentage of tokens that the first vocabulary needs fewer than the
second ("% fewer", positive means less fragmented) as the value on the full data and the 2.5th and 97.5th percentiles of
the resamples (95% interval). Three kinds of comparison are made: every vocabulary against GREEK-BERT; each vocabulary
against the next smaller size of the same implementation, algorithm and training sample; and each full-corpus
vocabulary against the sampled-corpus vocabularies of the same size.

`micro_sign` counts the micro sign (U+00B5) and the Greek small letter mu (U+03BC) in every part of the stratified
corpus (the 122 training parts and the two held-out sources) on the UTF-8 bytes, and aggregates them by source. On the
profile slice it counts the characters that would change under compatibility normalization (NFKC), the Greek ones
among them, the share of units that mix Greek and Latin letters, and the share of micro signs followed by a Greek
letter. For every vocabulary it counts the pieces that contain the micro sign. The statistics of the slice use the
same units as `profile`.

`profile` counts how often each piece occurs in the slice. `sparse_piece_share` is the share of ordinary pieces (not
special, not `[unused]`, not empty) that occur fewer than `SPARSE_THRESHOLD` (100) times and `unused_piece_share` the
share that never occur. They are relative indicators of how thinly a piece's embedding would be trained, not
estimates of its frequency in full-scale pretraining. `embedding_parameters` is vocabulary size times `HIDDEN_SIZE`
(768).

------------------------------------------------------------------------------------------------------------------------
Output files (in VOCAB_SELECTION_DIR)
------------------------------------------------------------------------------------------------------------------------
    vocab_wordpiece_evaluation[_full_sources][_micro_mapped].json              every run   (fragmentation)
    vocab_wordpiece_reference_evaluation[_full_sources][_micro_mapped].json    the reference vocabularies
    vocab_selection_benchmarks.json                                            benchmarks
    vocab_selection_profile.json                                               profile
    vocab_selection_micro_sign.json                                            micro_sign
    vocab_selection_report.txt                                                 the printed report
    data/                                                                      the downloaded UD, XNLI and GREEK-BERT files
The `vocab_wordpiece_*` files of the sample are the data of the two bar charts (vocab_wordpiece_charts.py).
`_full_sources` marks the complete sources.
"""

import contextlib
import functools
import hashlib
import io
import json
import multiprocessing
import os
import re
import unicodedata
import urllib.request
from collections import Counter
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import hf_hub_download
from transformers import BertTokenizer

from chart_lib.paths import DATA_ROOT, MODELS_RUNTIME_DIR, VOCAB_SELECTION_DIR
from chart_lib.vocab_runs import RUN_NAME, parse_run_name

# ---- Data locations ---------------------------------------------------------------------------------------------
HELD_OUT_SOURCES = ("hellenic_parliament_laws", "hellenic_parliament_plenary_sessions")
SAMPLE_DIR = Path(DATA_ROOT) / "bert_vocabulary_corpus/stratified_sampling/stratified_corpus"
COMPLETE_DIRS = {
    s: Path(DATA_ROOT) / s / "materialized/2026_06_10/bert_pretrain" for s in HELD_OUT_SOURCES
}
TRAINING_TEXT = Path(MODELS_RUNTIME_DIR).parent / "data" / "sampled_corpus_250000.txt"
RUNTIME_DIR = Path(MODELS_RUNTIME_DIR)
OUTPUT_DIR = Path(VOCAB_SELECTION_DIR)  # every result file of the analysis
DATA_DIR = (
    OUTPUT_DIR / "data"
)  # the downloaded UD, XNLI and GREEK-BERT files (about 1.5 MB), kept as the record of the inputs
GREEK_BERT = "greek_bert"
GREEK_BERT_REPO = "nlpaueb/bert-base-greek-uncased-v1"  # the reference vocabulary, pinned to the revision of the results
GREEK_BERT_REVISION = "ec2b8f88dd215b5246f2f850413d5bff90d7540d"
GREEK_BERT_SHA256 = "750948cd0d9af1a5af70c95f4d9ee1c76f25e029896952d541e40bbe9b618ffd"

# The settings of the matrix.
RESAMPLES, SEED = 2000, 42  # bootstrap resamples of the documents
PROFILE_RUNS = (
    "*_250000",
    "*_full",
)  # the runs of the profile: the 250,000-document samples and the full corpus
SLICE_MEGABYTES = 300  # the part of the training text that the profile reads
SPARSE_THRESHOLD = 100  # occurrences in the slice below which a piece is sparse
HIDDEN_SIZE = 768  # BERT-base, the width of the embedding rows

# Pinned downstream data: the last commit that changed the UD file (UD_Greek-GDT 2.17, 2025-08-26) and the revision of
# the XNLI dataset repository that holds the validation split.
UD_URL = (
    "https://raw.githubusercontent.com/UniversalDependencies/UD_Greek-GDT/"
    "20b7a3fde55eaaa3fbdc50e165852cc72575a28a/el_gdt-ud-dev.conllu"
)
UD_SHA256 = "53de54735051eecef04aa8c0f5f0fbf2466e0e0d4fd9dfd3d313560c394ddf41"
XNLI_REPO, XNLI_FILE = "facebook/xnli", "el/validation-00000-of-00001.parquet"
XNLI_REVISION = "b8dd5d7af51114dbda02c0e3f6133f332186418e"
XNLI_SHA256 = "d173137cc27825fb0cb1dea81310141a5206692d78c150e28d23dac6f3f30e8e"

MICRO_SIGN = "µ"  # U+00B5, used in some sources in place of the Greek letter mu
GREEK_SMALL_MU = "μ"  # U+03BC
SUFFIX_MAPPED = "_micro_mapped"


# ---- Text ---------------------------------------------------------------------------------------------------------
def read_text(path: Path) -> str:
    with path.open("rb") as fh:
        return zstd.ZstdDecompressor().stream_reader(fh).read().decode("utf-8")


def held_out_documents(text: str):
    """(source, document) pairs of the held-out sample (`text="sample"`) or the complete sources (`"complete"`)."""
    for source in HELD_OUT_SOURCES:
        paths = (
            sorted(SAMPLE_DIR.glob(f"{source}_stratified_part*.txt.zst"))
            if text == "sample"
            else sorted(COMPLETE_DIRS[source].glob("*.txt.zst"))
        )
        for path in paths:
            for document in read_text(path).split("\n\n"):
                if document.strip():
                    yield source, document.strip()


def deaccent_lower(text: str) -> str:
    """Lowercase, then NFD and drop the combining marks (the corpus normalization without punctuation padding)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn"
    )


def pad_punctuation(text: str) -> str:
    """Pad every Unicode punctuation character with spaces, as the corpus normalization does."""
    padded = "".join(f" {c} " if unicodedata.category(c).startswith("P") else c for c in text)
    return re.sub(r" {2,}", " ", padded).strip()


def ud_sentences(path: Path) -> list[str]:
    """Surface tokens of every sentence of a CoNLL-U file (a multiword token counts once), normalized."""
    sentences: list[str] = []
    tokens: list[str] = []
    skip_until = 0
    for line in path.open(encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if tokens:
                sentences.append(" ".join(tokens))
            tokens, skip_until = [], 0
        elif not line.startswith("#"):
            ident, form = line.split("\t")[:2]
            if "." in ident:  # empty node
                continue
            if "-" in ident:  # multiword token: keep the surface form, skip its parts
                skip_until = int(ident.split("-")[1])
                tokens.append(deaccent_lower(form))
            elif int(ident) > skip_until:
                tokens.append(deaccent_lower(form))
    return [s for s in sentences if s]


def downstream_texts(data_dir: Path) -> dict[str, list[str]]:
    """UD Greek-GDT dev and XNLI Greek dev sentences, downloaded once into `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ud_path = data_dir / "el_gdt-ud-dev.conllu"
    if not ud_path.exists():
        ud_path.write_bytes(urllib.request.urlopen(UD_URL, timeout=60).read())
    assert hashlib.sha256(ud_path.read_bytes()).hexdigest() == UD_SHA256, (
        f"{ud_path} is not the pinned UD file"
    )
    xnli_path = hf_hub_download(
        XNLI_REPO, XNLI_FILE, repo_type="dataset", revision=XNLI_REVISION, local_dir=data_dir
    )
    assert hashlib.sha256(Path(xnli_path).read_bytes()).hexdigest() == XNLI_SHA256, (
        f"{xnli_path} is not the pinned XNLI file"
    )
    pairs = pq.read_table(xnli_path).to_pylist()
    xnli = [
        pad_punctuation(deaccent_lower(row[k])) for row in pairs for k in ("premise", "hypothesis")
    ]
    return {"ud_gdt_dev": ud_sentences(ud_path), "xnli_el_dev": [s for s in xnli if s]}


# ---- Vocabularies and segmentation ---------------------------------------------------------------------------------
def bert_tokenizer(vocab_file: str | Path) -> BertTokenizer:
    # transformers v5: `BertTokenizer` is the tokenizers-backed (fast) class and takes `vocab`.
    tokenizer = BertTokenizer(vocab=str(vocab_file), do_lower_case=True, strip_accents=True)
    with open(vocab_file, encoding="utf-8") as vocab_lines:
        piece_count = sum(1 for _ in vocab_lines)
    assert len(tokenizer.get_vocab()) == piece_count, "duplicate pieces"
    return tokenizer


def greek_bert_vocabulary() -> Path:
    """The released GREEK-BERT `vocab.txt`, downloaded once into the data folder at its pinned revision."""
    path = Path(
        hf_hub_download(
            GREEK_BERT_REPO,
            "vocab.txt",
            revision=GREEK_BERT_REVISION,
            local_dir=DATA_DIR / "greek_bert",
        )
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == GREEK_BERT_SHA256, (
        f"{path} is not the pinned vocabulary"
    )
    return path


def vocabularies(patterns: tuple[str, ...] = ("*",)) -> dict[str, Path]:
    """name -> vocab.txt of the GREEK-BERT reference followed by the runs whose folder name matches a pattern."""
    found = {GREEK_BERT: greek_bert_vocabulary()}
    for pattern in patterns:
        for vocab in sorted(RUNTIME_DIR.glob(f"{pattern}/vocab.txt")):
            found[vocab.parent.name] = vocab
    return found


def segment(tokenizer: BertTokenizer, units: list[str], batch: int = 50_000) -> list[list[int]]:
    """Token ids of every unit, each segmented on its own."""
    ids = []
    for start in range(0, len(units), batch):
        ids.extend(
            tokenizer(
                units[start : start + batch],
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["input_ids"]
        )
    special = [i for i in tokenizer.all_special_ids if i != tokenizer.unk_token_id]
    assert not np.isin(np.fromiter(chain.from_iterable(ids), np.int64), special).any(), (
        "special token in the text"
    )
    return ids


def unit_statistics(tokenizer: BertTokenizer, ids: list[list[int]]) -> dict[str, np.ndarray]:
    """Per distinct unit: number of tokens, number of `[UNK]` and whether the unit is kept whole."""
    unk_id = tokenizer.unk_token_id
    tokens = np.fromiter(map(len, ids), np.int64, len(ids))
    unk = np.fromiter((x.count(unk_id) for x in ids), np.int64, len(ids))
    return {"tokens": tokens, "unk": unk, "whole": ((tokens == 1) & (unk == 0)).astype(np.int64)}


# ---- fragmentation ------------------------------------------------------------------------------------------------
def unit_counts(documents) -> dict[str, Counter]:
    """Whitespace-unit frequencies per source."""
    counts: dict[str, Counter] = {}
    for source, document in documents:
        counts.setdefault(source, Counter()).update(document.split())
    return counts


def map_micro_sign(counts: dict[str, Counter]) -> dict[str, Counter]:
    mapped: dict[str, Counter] = {}
    for source, counter in counts.items():
        mapped[source] = Counter()
        for unit, n in counter.items():
            mapped[source][unit.replace(MICRO_SIGN, GREEK_SMALL_MU)] += n
    return mapped


def summarize(stats: dict[str, int]) -> dict:
    return {
        **stats,
        "tokens_per_word": round(stats["num_tokens"] / stats["num_words"], 4),
        "unk_rate": round(stats["num_unk"] / stats["num_tokens"], 6),
        "whole_unit_share": round(stats["num_whole_units"] / stats["num_words"], 4),
    }


def score(
    table: dict[str, np.ndarray],
    micro: np.ndarray,
    counts_by_source: dict[str, np.ndarray],
    name: str,
) -> dict:
    """Overall and per-source results of one vocabulary, from its per-unit statistics and the unit frequencies."""
    by_source = {}
    for source, counts in sorted(counts_by_source.items()):
        by_source[source] = {
            "num_words": int(counts.sum()),
            "num_tokens": int(counts @ table["tokens"]),
            "num_unk": int(counts @ table["unk"]),
            "num_whole_units": int(counts @ table["whole"]),
            "num_unk_in_micro_sign_units": int(counts @ (table["unk"] * micro)),
        }
    overall = {k: sum(s[k] for s in by_source.values()) for k in next(iter(by_source.values()))}
    return {
        "run": name,
        "overall": summarize(overall),
        "by_source": {s: summarize(v) for s, v in by_source.items()},
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def fragmentation(text: str) -> None:
    """Score every vocabulary on the held-out `text` ("sample" or "complete"), as it is and with the micro sign mapped."""
    raw = unit_counts(held_out_documents(text))
    variants = {"": raw, SUFFIX_MAPPED: map_micro_sign(raw)}
    units = sorted({u for counts in variants.values() for c in counts.values() for u in c})
    position = {u: i for i, u in enumerate(units)}
    dense = {
        suffix: {
            s: np.bincount(
                [position[u] for u in c], weights=list(c.values()), minlength=len(units)
            ).astype(np.int64)
            for s, c in counts.items()
        }
        for suffix, counts in variants.items()
    }
    micro = np.array([MICRO_SIGN in u for u in units], dtype=np.int64)
    print(
        f"{sum(sum(c.values()) for c in raw.values()):,} units, {len(units):,} distinct (including the micro-sign "
        f"variant), text: {text}",
        flush=True,
    )

    results: dict[tuple[str, str], list] = {
        (suffix, kind): [] for suffix in variants for kind in ("runs", "references")
    }
    for name, vocab_file in vocabularies().items():
        tokenizer = bert_tokenizer(vocab_file)
        table = unit_statistics(tokenizer, segment(tokenizer, units))
        kind = "references" if name == GREEK_BERT else "runs"
        scored = {suffix: score(table, micro, dense[suffix], name) for suffix in variants}
        for suffix, result in scored.items():
            results[(suffix, kind)].append(result)
        print(
            f"  {name}: as is {scored['']['overall']['tokens_per_word']:.4f}, "
            f"micro sign mapped {scored[SUFFIX_MAPPED]['overall']['tokens_per_word']:.4f}",
            flush=True,
        )

    stem = "_full_sources" if text == "complete" else ""
    for (suffix, kind), rows in results.items():
        if rows:
            prefix = (
                "vocab_wordpiece_evaluation"
                if kind == "runs"
                else "vocab_wordpiece_reference_evaluation"
            )
            file_name = prefix.replace("evaluation", f"evaluation{stem}") + suffix + ".json"
            write_json(OUTPUT_DIR / file_name, rows)


# ---- benchmarks -----------------------------------------------------------------------------------------------------
def document_index(documents: list[list[str]], position: dict[str, int]):
    """All unit indices of the documents (each a list of units) in order, and the start offset of every document."""
    flat = np.fromiter((position[w] for d in documents for w in d), np.int64)
    lengths = np.fromiter(map(len, documents), np.int64, len(documents))
    return flat, np.concatenate([[0], np.cumsum(lengths)[:-1]])


def document_counts(
    table: dict[str, np.ndarray], flat: np.ndarray, starts: np.ndarray
) -> np.ndarray:
    """Per document: units, tokens, `[UNK]` tokens and units kept whole (columns 0-3)."""

    def sums(values):
        return np.add.reduceat(values[flat], starts)

    return np.stack(
        [
            np.add.reduceat(np.ones(len(flat), np.int64), starts),
            sums(table["tokens"]),
            sums(table["unk"]),
            sums(table["whole"]),
        ],
        axis=1,
    )


def bootstrap_ratios(
    counts: dict[str, np.ndarray], resamples: int, seed: int, chunk: int = 250
) -> dict[str, np.ndarray]:
    """Tokens per unit of every vocabulary in `resamples` resamples of the documents, shared by all vocabularies."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(counts.values())))
    ratios = {name: np.empty(resamples) for name in counts}
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        draw = rng.integers(0, n, size=(size, n))
        units = next(iter(counts.values()))[:, 0][draw].sum(axis=1)  # the same for every vocabulary
        for name, c in counts.items():
            ratios[name][start : start + size] = c[:, 1][draw].sum(axis=1) / units
    return ratios


def comparison_pairs(names: list[str]) -> list[tuple[str, str, str]]:
    """(first, second, kind): the comparisons of the analysis, see the module docstring."""
    pairs = [(n, GREEK_BERT, "vs_greek_bert") for n in names if n != GREEK_BERT]
    runs = {parse_run_name(n): n for n in names if RUN_NAME.match(n)}
    for (engine, model, size, sample), n in runs.items():
        larger = [
            s for (e, m, s, smp) in runs if (e, m, smp) == (engine, model, sample) and s > size
        ]
        if larger:
            pairs.append((runs[(engine, model, min(larger), sample)], n, "next_larger_size"))
        if sample == "full":
            pairs += [
                (n, other, "full_vs_sample")
                for (e, m, s, smp), other in runs.items()
                if (e, m, s) == (engine, model, size) and smp != "full"
            ]
    return pairs


def benchmarks() -> None:
    texts = downstream_texts(DATA_DIR)
    held_out = [d for _, d in held_out_documents("sample")]
    texts["held_out_sample"] = [d.replace(MICRO_SIGN, GREEK_SMALL_MU) for d in held_out]
    words = {name: [d.split() for d in docs] for name, docs in texts.items()}
    units = sorted({w for docs in words.values() for d in docs for w in d})
    position = {u: i for i, u in enumerate(units)}
    index = {name: document_index(docs, position) for name, docs in words.items()}
    print(
        {
            name: f"{len(docs)} documents, {len(index[name][0]):,} units"
            for name, docs in texts.items()
        },
        flush=True,
    )

    counts: dict[str, dict[str, np.ndarray]] = {name: {} for name in texts}
    for name, vocab_file in vocabularies().items():
        tokenizer = bert_tokenizer(vocab_file)
        table = unit_statistics(tokenizer, segment(tokenizer, units))
        for data_set, (flat, starts) in index.items():
            counts[data_set][name] = document_counts(table, flat, starts)
        print(f"  {name}", flush=True)

    names = list(next(iter(counts.values())))
    pairs = comparison_pairs(names)
    result: dict[str, Any] = {
        "resamples": RESAMPLES,
        "seed": SEED,
        "data": {},
        "vocabularies": {},
        "comparisons": [],
    }
    ratios = {}
    for data_set, per_vocab in counts.items():
        ratios[data_set] = bootstrap_ratios(per_vocab, RESAMPLES, SEED)
        total = {n: c.sum(axis=0) for n, c in per_vocab.items()}
        result["data"][data_set] = {
            "documents": len(texts[data_set]),
            "units": int(total[names[0]][0]),
        }
        for n, t in total.items():
            result["vocabularies"].setdefault(n, {})[data_set] = {
                "tokens_per_unit": float(t[1] / t[0]),
                "whole_unit_share": float(t[3] / t[0]),
                "unk_share": float(t[2] / t[1]),
            }
    for first, second, kind in pairs:
        row: dict[str, Any] = {"first": first, "second": second, "kind": kind}
        for data_set, per_vocab in counts.items():
            a, b = per_vocab[first].sum(axis=0), per_vocab[second].sum(axis=0)
            fewer = 100 * (1 - ratios[data_set][first] / ratios[data_set][second])
            low, high = np.percentile(fewer, [2.5, 97.5])
            row[data_set] = {
                "pct_fewer": float(100 * (1 - (a[1] / a[0]) / (b[1] / b[0]))),
                "ci95": [float(low), float(high)],
            }
        result["comparisons"].append(row)
    write_json(OUTPUT_DIR / "vocab_selection_benchmarks.json", result)


# ---- profile --------------------------------------------------------------------------------------------------------
def read_slice(path: Path, megabytes: int) -> list[str]:
    """Non-empty lines of the start of the file, up to `megabytes` MB (lines are documents or paragraphs)."""
    lines, size = [], 0
    with path.open(encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if line:
                lines.append(line)
                size += len(line.encode("utf-8"))
            if size > megabytes * 1_000_000:
                break
    return lines


def profile_vocabulary(vocab_file: Path, counts: Counter, hidden_size: int, threshold: int) -> dict:
    tokenizer = bert_tokenizer(vocab_file)
    units = list(counts)
    ids = segment(tokenizer, units)
    pieces = [line.rstrip("\n") for line in vocab_file.open(encoding="utf-8")]
    lengths = np.fromiter(map(len, ids), np.int64, len(ids))
    uses = np.bincount(
        np.fromiter(chain.from_iterable(ids), np.int64),
        weights=np.repeat(np.fromiter(counts.values(), np.int64, len(units)), lengths),
        minlength=len(pieces),
    )
    ordinary = np.array([bool(p) and not p.startswith("[") for p in pieces])
    return {
        "vocab_size": len(pieces),
        "slice_tokens": int(uses.sum()),
        "sparse_threshold": threshold,
        "sparse_piece_share": float((uses[ordinary] < threshold).mean()),
        "unused_piece_share": float((uses[ordinary] == 0).mean()),
        "embedding_parameters": len(pieces) * hidden_size,
        "embedding_megabytes_fp32": len(pieces) * hidden_size * 4 / 1e6,
    }


def profile() -> None:
    lines = read_slice(TRAINING_TEXT, SLICE_MEGABYTES)
    counts = Counter(w for line in lines for w in line.split())
    print(
        f"Training slice: {len(lines):,} lines, {sum(counts.values()):,} units, {len(counts):,} distinct",
        flush=True,
    )
    results = {}
    for name, vocab_file in vocabularies(PROFILE_RUNS).items():
        results[name] = profile_vocabulary(vocab_file, counts, HIDDEN_SIZE, SPARSE_THRESHOLD)
        print(
            f"  {name}: sparse {100 * results[name]['sparse_piece_share']:.1f}%, "
            f"unused {100 * results[name]['unused_piece_share']:.1f}%",
            flush=True,
        )
    write_json(OUTPUT_DIR / "vocab_selection_profile.json", results)


# ---- micro sign -----------------------------------------------------------------------------------------------------
MICRO_BYTES, MU_BYTES = MICRO_SIGN.encode("utf-8"), GREEK_SMALL_MU.encode("utf-8")


@functools.cache
def script_of(character: str) -> str | None:
    """ "greek" or "latin" for a letter of that script (by its Unicode name), otherwise None."""
    name = unicodedata.name(character, "")
    return "greek" if name.startswith("GREEK") else "latin" if name.startswith("LATIN") else None


def count_in_part(path: Path) -> tuple[str, int, int]:
    """(source, micro signs, Greek small letters mu) of one part of the stratified corpus, counted on the UTF-8 bytes."""
    micro = mu = 0
    tail = b""  # the last byte of the previous chunk, in case a two-byte character is split between chunks
    with path.open("rb") as fh:
        reader = zstd.ZstdDecompressor().stream_reader(fh)
        while chunk := reader.read(1 << 25):
            data = tail + chunk
            micro += data.count(MICRO_BYTES)
            mu += data.count(MU_BYTES)
            tail = data[-1:]
    return re.sub(r"_stratified_part\d+\.txt\.zst$", "", path.name), micro, mu


def slice_character_statistics(counts: Counter) -> dict:
    """The micro sign and the compatibility characters in the units of the profile slice."""
    characters: Counter[str] = Counter()
    units = sum(counts.values())
    micro = followed = mixed = 0
    for unit, n in counts.items():
        for character in unit:
            characters[character] += n
        for i, character in enumerate(unit):
            if character == MICRO_SIGN:
                micro += n
                followed += n * (i + 1 < len(unit) and script_of(unit[i + 1]) == "greek")
        if {"greek", "latin"} <= {script_of(c) for c in unit}:
            mixed += n
    changed = {c: n for c, n in characters.items() if unicodedata.normalize("NFKC", c) != c}

    def describe(ranked):
        return [
            {
                "character": c,
                "code_point": f"U+{ord(c):04X}",
                "name": unicodedata.name(c),
                "count": n,
            }
            for n, c in ranked
        ]

    ranked = sorted(((n, c) for c, n in changed.items()), reverse=True)
    greek_forms = [(n, c) for n, c in ranked if script_of(c) == "greek"]
    return {
        "units": units,
        "characters": sum(characters.values()),
        "micro_signs": micro,
        "micro_signs_followed_by_greek_letter": followed,
        "nfkc_changed_characters": {
            "distinct": len(changed),
            "distinct_other_than_micro_sign": len(changed) - (MICRO_SIGN in changed),
            "occurrences": sum(changed.values()),
        },
        "nfkc_most_frequent": describe(ranked[:15]),
        "greek_compatibility_characters": describe(greek_forms),
        "greek_letter_symbols": describe(
            [(n, c) for n, c in greek_forms if unicodedata.name(c).endswith(" SYMBOL")]
        ),
        "mixed_greek_latin_units": mixed,
    }


def micro_sign() -> None:
    parts = sorted(SAMPLE_DIR.glob("*.txt.zst"))
    print(
        f"Counting the micro sign and the Greek mu in {len(parts)} parts of the stratified corpus",
        flush=True,
    )
    by_source: dict[str, dict[str, int]] = {}
    with multiprocessing.Pool(min(8, os.cpu_count() or 1)) as pool:
        for source, micro, mu in pool.imap_unordered(count_in_part, parts):
            totals = by_source.setdefault(source, {"micro_signs": 0, "greek_mu": 0})
            totals["micro_signs"] += micro
            totals["greek_mu"] += mu
    counts = Counter(w for line in read_slice(TRAINING_TEXT, SLICE_MEGABYTES) for w in line.split())
    pieces = {
        name: sum(MICRO_SIGN in line for line in vocab_file.open(encoding="utf-8"))
        for name, vocab_file in vocabularies().items()
    }
    write_json(
        OUTPUT_DIR / "vocab_selection_micro_sign.json",
        {
            "stratified_corpus": {
                "parts": len(parts),
                "by_source": dict(sorted(by_source.items())),
            },
            "slice": slice_character_statistics(counts),
            "vocabulary_pieces_with_micro_sign": pieces,
        },
    )


# ---- report ---------------------------------------------------------------------------------------------------------
TABLE_ROWS = [
    ("GREEK-BERT (released), 35k", GREEK_BERT),
    ("SentencePiece Unigram, 35k (250,000 documents)", "sentencepiece_unigram_35000_250000"),
    ("Hugging Face Tokenizers BPE, 35k", "hf_tokenizers_bpe_35000_full"),
    ("Hugging Face Tokenizers BPE, 50k", "hf_tokenizers_bpe_50000_full"),
    ("Hugging Face Tokenizers BPE, 75k", "hf_tokenizers_bpe_75000_full"),
]


def report() -> None:
    out, runtime = OUTPUT_DIR, RUNTIME_DIR

    def overall(file_name: str) -> dict[str, dict]:
        """The results of a file by run, with the rates recomputed from the counts (the stored ones are rounded)."""
        path = out / file_name
        rows = {r["run"]: r for r in json.load(path.open())} if path.exists() else {}
        for row in rows.values():
            for stats in (row["overall"], *row["by_source"].values()):
                stats.update(
                    tokens_per_word=stats["num_tokens"] / stats["num_words"],
                    unk_rate=stats["num_unk"] / stats["num_tokens"],
                    whole_unit_share=stats["num_whole_units"] / stats["num_words"],
                )
        return rows

    def fewer(a: float, b: float) -> str:
        return f"{100 * (1 - a / b):+.2f}%"

    def difference(a: float, b: float, reference: bool) -> str:
        """Relative difference a / b - 1 (negative: a needs fewer tokens), or "reference" for the baseline row."""
        return "reference" if reference else f"{100 * (a / b - 1):+.2f}%"

    sample = {
        **overall("vocab_wordpiece_evaluation_micro_mapped.json"),
        **overall("vocab_wordpiece_reference_evaluation_micro_mapped.json"),
    }
    sample_raw = {
        **overall("vocab_wordpiece_evaluation.json"),
        **overall("vocab_wordpiece_reference_evaluation.json"),
    }
    complete = {
        **overall("vocab_wordpiece_evaluation_full_sources_micro_mapped.json"),
        **overall("vocab_wordpiece_reference_evaluation_full_sources_micro_mapped.json"),
    }
    profile = (
        json.load((out / "vocab_selection_profile.json").open())
        if (out / "vocab_selection_profile.json").exists()
        else {}
    )
    benchmarks = (
        json.load((out / "vocab_selection_benchmarks.json").open())
        if (out / "vocab_selection_benchmarks.json").exists()
        else None
    )

    def minutes(run):
        return json.load((runtime / run / "run_config.json").open())["train_seconds"] / 60

    print("== GREEK-BERT on the held-out sample, micro sign kept vs mapped")
    for label, rows in (("as is ", sample_raw), ("mapped", sample)):
        if GREEK_BERT in rows:
            o = rows[GREEK_BERT]["overall"]
            per_source = {
                s.replace("hellenic_parliament_", ""): f"{100 * v['unk_rate']:.4f}%"
                for s, v in rows[GREEK_BERT]["by_source"].items()
            }
            print(
                f"  {label}: {o['tokens_per_word']:.4f} tokens/unit, {100 * o['whole_unit_share']:.1f}% whole, "
                f"[UNK] {o['num_unk']:,} ({100 * o['unk_rate']:.3f}%), by source {per_source}, "
                f"[UNK] in micro-sign units {o['num_unk_in_micro_sign_units']:,}"
            )

    for title, rows in (
        ("held-out sample, micro sign mapped", sample),
        ("complete sources, micro sign mapped", complete),
    ):
        if GREEK_BERT in rows:
            gb = rows[GREEK_BERT]["overall"]["tokens_per_word"]
            print(
                f"\n== 35k candidates against GREEK-BERT ({gb:.4f}), {title}: tokens/unit and % fewer"
            )
            for run in (
                "hf_tokenizers_bpe_35000_250000",
                "sentencepiece_bpe_35000_250000",
                "hf_tokenizers_bpe_35000_2000000",
                "sentencepiece_bpe_35000_2000000",
                "sentencepiece_unigram_35000_250000",
                "hf_tokenizers_bpe_35000_full",
            ):
                if run in rows:
                    t = rows[run]["overall"]["tokens_per_word"]
                    print(f"  {run:36s} {t:.4f} {fewer(t, gb)}")

    if complete:
        print("\n== Table 12 (complete sources, micro sign mapped)")
        print(
            "| Vocabulary | Tokens per unit | Change vs GREEK-BERT | Units kept whole | [UNK] share | Embedding parameters | "
            "Sparse pieces | Unused pieces | Training time |"
        )
        gb = complete[GREEK_BERT]["overall"]["tokens_per_word"]
        for label, run in TABLE_ROWS:
            o = complete[run]["overall"]
            change = (
                "Baseline"
                if run == GREEK_BERT
                else (
                    f"{abs(100 * (1 - o['tokens_per_word'] / gb)):.1f}% {'fewer' if o['tokens_per_word'] < gb else 'more'}"
                )
            )
            p = profile.get(run, {})
            print(
                f"| {label} | {o['tokens_per_word']:.3f} | {change} | {100 * o['whole_unit_share']:.1f}% | "
                f"{100 * o['unk_rate']:.3f}% | {p.get('embedding_parameters', 0) / 1e6:.1f} M | "
                f"{100 * p.get('sparse_piece_share', float('nan')):.1f}% | {100 * p.get('unused_piece_share', float('nan')):.1f}% | "
                f"{'n/a' if run == GREEK_BERT else f'{minutes(run):.1f} min'} |"
            )

        print("\n== Vocabulary size and training-corpus size (HF BPE, complete sources)")
        t = {
            v: complete[f"hf_tokenizers_bpe_{v}_full"]["overall"]["tokens_per_word"]
            for v in (35000, 50000, 75000)
        }
        for a, b in ((35000, 50000), (50000, 75000)):
            d = 100 * (1 - t[b] / t[a])
            print(
                f"  {a // 1000}k -> {b // 1000}k: {d:.2f}% fewer tokens, {d / ((b - a) / 1e4):.2f}% per 10,000 pieces, "
                f"+{(b - a) * HIDDEN_SIZE / 1e6:.1f} M embedding parameters"
            )
        for v in t:
            s = complete[f"hf_tokenizers_bpe_{v}_250000"]["overall"]["tokens_per_word"]
            print(
                f"  {v // 1000}k full corpus vs 250,000 documents: {100 * (1 - t[v] / s):+.2f}% (positive: full needs fewer tokens)"
            )
        print(
            "  training minutes: HF BPE 250,000 documents "
            + ", ".join(f"{minutes(f'hf_tokenizers_bpe_{v}_250000'):.1f}" for v in t)
            + "; SP BPE 250,000 documents "
            + ", ".join(f"{minutes(f'sentencepiece_bpe_{v}_250000'):.1f}" for v in t)
            + "; HF BPE full "
            + ", ".join(f"{minutes(f'hf_tokenizers_bpe_{v}_full'):.1f}" for v in t)
        )

        print(
            "\n== Training-corpus size (HF BPE): tokens per unit and difference from the full-corpus vocabulary of the "
            "same size; negative = needs fewer tokens than the full-corpus vocabulary"
        )
        print(
            "| Size | Training corpus | Corpus size | Training time | Complete sources | Difference | UD Greek GDT | XNLI |"
        )
        sets = benchmarks["vocabularies"] if benchmarks else {}
        for v in t:
            full = f"hf_tokenizers_bpe_{v}_full"
            for corpus, label in (
                ("250000", "250,000 documents"),
                ("2000000", "2,000,000 documents"),
                ("full", "Full corpus"),
            ):
                run = f"hf_tokenizers_bpe_{v}_{corpus}"
                if run not in complete:
                    continue
                tokens = complete[run]["overall"]["tokens_per_word"]
                is_full = run == full
                downstream = ["n/a", "n/a"]
                if run in sets and full in sets:
                    downstream = [
                        difference(
                            sets[run][s]["tokens_per_unit"],
                            sets[full][s]["tokens_per_unit"],
                            is_full,
                        )
                        for s in ("ud_gdt_dev", "xnli_el_dev")
                    ]
                size_gb = (
                    json.load((runtime / run / "run_config.json").open())["corpus_parts"]["bytes"]
                    / 1e9
                )
                print(
                    f"| {v // 1000}k | {label} | {size_gb:.2f} GB | {minutes(run):.1f} min | {tokens:.4f} | "
                    f"{difference(tokens, t[v], is_full)} | {downstream[0]} | {downstream[1]} |"
                )

        print(
            "\n== HF BPE against SentencePiece BPE of the same size and training sample (tokens per unit, % difference)"
        )
        for title, rows in (("held-out sample", sample), ("complete sources", complete)):
            gaps = {
                name: 100
                * (
                    rows[name]["overall"]["tokens_per_word"]
                    / rows[name.replace("hf_tokenizers", "sentencepiece")]["overall"][
                        "tokens_per_word"
                    ]
                    - 1
                )
                for name in rows
                if name.startswith("hf_tokenizers_bpe")
                and not name.endswith("_full")
                and name.replace("hf_tokenizers", "sentencepiece") in rows
            }
            widest = max(gaps, key=lambda name: abs(gaps[name]))
            print(
                f"  {title}: {len(gaps)} pairs, from {min(gaps.values()):+.2f}% to {max(gaps.values()):+.2f}%, "
                f"widest {widest} ({gaps[widest]:+.2f}%)"
            )

        if benchmarks:
            print(
                "\n== Sampled vocabularies against the full-corpus vocabulary of the same size (HF BPE, % difference in "
                "tokens per unit; negative: the sampled vocabulary needs fewer tokens)"
            )
            diffs = {}
            for v in t:
                for sample_size in ("100000", "200000", "250000", "500000", "1000000", "2000000"):
                    run, full = (
                        f"hf_tokenizers_bpe_{v}_{sample_size}",
                        f"hf_tokenizers_bpe_{v}_full",
                    )
                    values = {
                        "complete_sources": complete[run]["overall"]["tokens_per_word"]
                        / complete[full]["overall"]["tokens_per_word"]
                    }
                    for data_set in benchmarks["data"]:
                        values[data_set] = (
                            benchmarks["vocabularies"][run][data_set]["tokens_per_unit"]
                            / benchmarks["vocabularies"][full][data_set]["tokens_per_unit"]
                        )
                    diffs[run] = {k: 100 * (x - 1) for k, x in values.items()}
            for title, subset in (
                ("250,000 and 2,000,000 documents", ("250000", "2000000")),
                (
                    "all six training-sample sizes",
                    ("100000", "200000", "250000", "500000", "1000000", "2000000"),
                ),
            ):
                subset_values = [
                    x
                    for run, d in diffs.items()
                    if run.rsplit("_", 1)[1] in subset
                    for x in d.values()
                ]
                print(
                    f"  {title}: {len(subset_values)} comparisons ({len(set(diffs[next(iter(diffs))]))} data sets), "
                    f"from {min(subset_values):+.3f}% to {max(subset_values):+.3f}%, absolute "
                    f"{min(map(abs, subset_values)):.3f}% to {max(map(abs, subset_values)):.3f}%, "
                    f"sampled vocabulary lower in {sum(x < 0 for x in subset_values)}"
                )

    micro_path = out / "vocab_selection_micro_sign.json"
    if micro_path.exists():
        micro_data = json.load(micro_path.open())
        sources = micro_data["stratified_corpus"]["by_source"]

        def share(items) -> float:
            micro_signs, mus = (sum(v[key] for v in items) for key in ("micro_signs", "greek_mu"))
            return 100 * micro_signs / (micro_signs + mus) if micro_signs + mus else 0.0

        training = [v for k, v in sources.items() if not k.startswith("hellenic_parliament")]
        print(
            f"\n== Micro sign as a share of the micro signs and Greek mu in the stratified corpus "
            f"({micro_data['stratified_corpus']['parts']} parts)"
        )
        print(
            f"  all parts {share(sources.values()):.3f}% ({sum(v['micro_signs'] for v in sources.values()):,} micro signs, "
            f"{sum(v['greek_mu'] for v in sources.values()):,} Greek mu); training sources {share(training):.3f}%"
        )
        for source, v in sorted(sources.items(), key=lambda item: -share([item[1]])):
            if share([v]) >= 0.05:
                print(
                    f"  {source:46s} micro {v['micro_signs']:>10,}  mu {v['greek_mu']:>13,}  {share([v]):6.2f}%"
                )
        s = micro_data["slice"]
        print("\n== Characters of the 300 MB training slice")
        print(
            f"  {s['characters']:,} characters in {s['units']:,} units; {s['micro_signs']:,} micro signs, "
            f"{100 * s['micro_signs_followed_by_greek_letter'] / s['micro_signs']:.1f}% followed by a Greek letter"
        )
        n = s["nfkc_changed_characters"]
        print(
            f"  NFKC would change {n['distinct']} distinct characters ({n['distinct_other_than_micro_sign']} besides the "
            f"micro sign), {n['occurrences']:,} occurrences"
        )

        def line(items):
            return ", ".join(f"{c['character']} {c['code_point']} {c['count']:,}" for c in items)

        print("  most frequent:", line(s["nfkc_most_frequent"][:10]))
        print("  Greek characters among them:", line(s["greek_compatibility_characters"][:8]))
        print(
            "  Greek letter symbols (beta, theta, phi, pi, kappa, rho, ...):",
            line(s["greek_letter_symbols"]),
        )
        print(
            f"  units mixing Greek and Latin letters: {s['mixed_greek_latin_units']:,} "
            f"({100 * s['mixed_greek_latin_units'] / s['units']:.3f}% of units)"
        )
        print(
            "\n== Pieces that contain the micro sign (never produced when the micro sign is mapped)"
        )
        for name, count in micro_data["vocabulary_pieces_with_micro_sign"].items():
            if name == GREEK_BERT or re.search(r"_(50000|75000|35000)_full$", name):
                print(f"  {name:36s} {count}")

    if benchmarks:
        print(
            "\n== UD / XNLI / held-out sample: % fewer tokens than GREEK-BERT, 95% paired bootstrap interval"
        )
        sets = list(benchmarks["data"])
        print(
            "  GREEK-BERT [UNK] share:",
            {
                s: f"{100 * benchmarks['vocabularies'][GREEK_BERT][s]['unk_share']:.3f}%"
                for s in sets
            },
        )
        for row in benchmarks["comparisons"]:
            if row["kind"] == "vs_greek_bert" and re.search(
                r"_(35000|50000|75000)_(250000|full)$", row["first"]
            ):
                print(
                    f"  {row['first']:36s}",
                    " | ".join(
                        f"{s} {row[s]['pct_fewer']:+.1f} [{row[s]['ci95'][0]:+.1f}, {row[s]['ci95'][1]:+.1f}]"
                        for s in sets
                    ),
                )
        print("  size steps and full-vs-sample (HF BPE):")
        for row in benchmarks["comparisons"]:
            if (
                row["kind"] != "vs_greek_bert"
                and row["first"].startswith("hf_tokenizers_bpe")
                and (
                    row["kind"] == "next_larger_size"
                    and row["first"].endswith("_full")
                    or row["kind"] == "full_vs_sample"
                    and row["second"].endswith("_250000")
                )
            ):
                print(
                    f"  {row['first']} vs {row['second']}:",
                    " | ".join(
                        f"{s} {row[s]['pct_fewer']:+.2f} [{row[s]['ci95'][0]:+.2f}, {row[s]['ci95'][1]:+.2f}]"
                        for s in sets
                    ),
                )


# ---- Main ------------------------------------------------------------------------------------------------------------
def report_and_save() -> None:
    """Print the report and keep a copy of it with the results."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        report()
    print(buffer.getvalue())
    (OUTPUT_DIR / "vocab_selection_report.txt").write_text(buffer.getvalue(), encoding="utf-8")


def main() -> None:
    fragmentation("sample")
    fragmentation("complete")
    benchmarks()
    profile()
    micro_sign()
    report_and_save()


if __name__ == "__main__":
    main()
