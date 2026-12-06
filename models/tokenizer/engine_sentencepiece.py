from pathlib import Path

import sentencepiece as spm

from tokenizer.special_tokens import CLS, MASK, PAD, SEP, UNK


def train_sentencepiece(
    corpus_parts: list[Path],
    output_dir: Path,
    model_prefix: str,
    vocab_size: int,
    model_type: str,
    character_coverage: float,
    num_threads: int,
) -> Path:
    """
    Train a SentencePiece model, reserving the 5 BERT special tokens at ids 0-4.

    `pad`/`unk` use SentencePiece's own reserved slots (`bos`/`eos` disabled —
    BERT doesn't use them); `[CLS]`/`[SEP]`/`[MASK]` are control symbols, so
    they're never split out of raw input text.

    `normalization_rule_name="identity"`: the corpus is pre-normalized upstream
    (NFD decomposition → Mn-category accent strip → lowercase), matching the
    approach used by Greek-BERT. No SentencePiece built-in rule (including
    `nmt_nfkc_cf`) can replicate NFD+Mn stripping, so normalization cannot be
    baked into the model — callers must pre-normalize with `normalize_greek()`
    at inference time. `identity` makes this contract explicit.

    No training-seed param exists in this build — `input_sentence_size=0`
    (full corpus, no sampling) + `shuffle_input_sentence=False` (deterministic
    processing order) makes training reproducible without one.

    `train_extremely_large_corpus=True`: switches Unigram's suffix array
    index from 32-bit to 64-bit, required once the corpus exceeds ~2 billion
    characters (32-bit `node_int_type` overflow) — without it Unigram
    training hard-fails with "Input corpus too large". Passed unconditionally
    since it's a no-op for BPE/other model types.
    """
    spm.SentencePieceTrainer.train(
        input=",".join(str(p) for p in corpus_parts),
        model_prefix=str(output_dir / model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        num_threads=num_threads,
        input_sentence_size=0,
        shuffle_input_sentence=False,
        normalization_rule_name="identity",
        pad_id=0,
        pad_piece=PAD,
        unk_id=1,
        unk_piece=UNK,
        bos_id=-1,
        eos_id=-1,
        control_symbols=[CLS, SEP, MASK],
        train_extremely_large_corpus=True,
    )
    return Path(f"{output_dir / model_prefix}.model")


def load_sentencepiece(model_path: Path) -> spm.SentencePieceProcessor:
    """Load a trained SentencePiece model for tokenizing held-out text."""
    return spm.SentencePieceProcessor(model_file=str(model_path))


def tokenize_sentencepiece(processor: spm.SentencePieceProcessor, text: str) -> list[str]:
    """Tokenize a line of text into SentencePiece pieces (e.g. for fragmentation eval)."""
    pieces: list[str] = processor.encode(text, out_type=str)
    return pieces


def read_sentencepiece_vocab(model_path: Path) -> list[tuple[str, float | None]]:
    """
    Read back the trained model's vocab as ordered (piece, score) pairs.

    `score` is SentencePiece's own log-likelihood score per piece (the same
    value written to the `.vocab` sidecar file when
    `vocabulary_output_piece_score=True`, SentencePiece's default).
    """
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    return [
        (processor.id_to_piece(i), processor.get_score(i)) for i in range(processor.vocab_size())
    ]
