"""Train one (engine, model_type, vocab_size, sample_doc_count) vocabulary and record its config."""

import json
import time
from pathlib import Path

from tqdm.auto import tqdm

from tokenizer.engine_hf_tokenizers import read_hf_tokenizer_vocab, train_hf_tokenizer
from tokenizer.engine_sentencepiece import read_sentencepiece_vocab, train_sentencepiece
from tokenizer.special_tokens import BERT_SPECIAL_TOKENS
from tokenizer.vocab_export import (
    export_wordpiece_vocab,
    write_bert_tokenizer_files,
    write_vocab_file,
)


def write_run_config(
    run_dir: Path,
    engine: str,
    model_type: str,
    vocab_size: int,
    sample_doc_count: int | None,
    sample_seed: int,
    character_coverage: float,
    corpus_parts: list[Path],
    num_pieces: int,
    train_seconds: float,
    num_threads: int,
) -> None:
    """Write every parameter needed to reproduce and interpret this run later."""
    config = {
        "engine": engine,
        "model_type": model_type,
        "vocab_size_requested": vocab_size,
        "vocab_size_actual": num_pieces,
        "character_coverage": character_coverage if engine == "sentencepiece" else None,
        "shuffle_input_sentence": False if engine == "sentencepiece" else None,
        "normalization": "identity",
        "special_tokens": BERT_SPECIAL_TOKENS,
        # SentencePiece: passed as num_threads. HF tokenizers: process-global
        # RAYON_NUM_THREADS, set matrix-wide by the caller.
        "num_threads": num_threads,
        "train_seconds": round(train_seconds, 3),
        "is_full_corpus": sample_doc_count is None,
        "sample_doc_count": sample_doc_count,
        "sample_seed": sample_seed if sample_doc_count is not None else None,
        "corpus_parts": {
            "count": len(corpus_parts),
            "bytes": sum(p.stat().st_size for p in corpus_parts),
        },
    }
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def run_one(
    engine: str,
    model_type: str,
    vocab_size: int,
    sample_doc_count: int | None,
    sample_seed: int,
    character_coverage: float,
    corpus_parts: list[Path],
    output_dir: Path,
    num_threads: int,
) -> None:
    """
    Train one vocabulary and write its native model, WordPiece export, and
    run_config.json. `sample_doc_count=None` trains directly on `corpus_parts`
    (no sampling) — the run name/config use "full" in place of a doc count.
    """
    sample_label = "full" if sample_doc_count is None else str(sample_doc_count)
    run_name = f"{engine}_{model_type}_{vocab_size}_{sample_label}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = f"modern_greek_{run_name}"

    train_start = time.monotonic()
    if engine == "sentencepiece":
        model_path = train_sentencepiece(
            corpus_parts=corpus_parts,
            output_dir=run_dir,
            model_prefix=file_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
            character_coverage=character_coverage,
            num_threads=num_threads,
        )
        train_seconds = time.monotonic() - train_start
        pieces_with_scores = read_sentencepiece_vocab(model_path)
        # SentencePiece already writes its own native .vocab during training.
    elif engine == "hf_tokenizers":
        tokenizer_path = train_hf_tokenizer(
            corpus_parts=corpus_parts,
            output_dir=run_dir,
            file_prefix=file_prefix,
            vocab_size=vocab_size,
            model_type=model_type,
        )
        train_seconds = time.monotonic() - train_start
        pieces_with_scores = read_hf_tokenizer_vocab(tokenizer_path)
        write_vocab_file(pieces_with_scores, run_dir / f"{file_prefix}.vocab")
    else:
        raise ValueError(f"Unknown engine: {engine!r}")

    export_wordpiece_vocab(pieces_with_scores, run_dir / f"{file_prefix}_wordpiece_vocab.txt")
    write_bert_tokenizer_files(pieces_with_scores, run_dir)
    write_run_config(
        run_dir,
        engine,
        model_type,
        vocab_size,
        sample_doc_count,
        sample_seed,
        character_coverage,
        corpus_parts,
        len(pieces_with_scores),
        train_seconds,
        num_threads,
    )
    tqdm.write(
        f"[{engine}/{model_type}/{vocab_size}/{sample_label}] wrote "
        f"{len(pieces_with_scores)} pieces to {run_dir} in {train_seconds:.1f}s"
    )
