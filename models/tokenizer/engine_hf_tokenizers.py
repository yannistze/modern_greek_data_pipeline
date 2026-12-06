import json
from pathlib import Path

from tokenizers import Regex, Tokenizer
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers.models import BPE, Unigram
from tokenizers.normalizers import NFD, Lowercase, Replace, Sequence, StripAccents
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.trainers import BpeTrainer, UnigramTrainer

from tokenizer.special_tokens import BERT_SPECIAL_TOKENS, UNK


def train_hf_tokenizer(
    corpus_parts: list[Path],
    output_dir: Path,
    file_prefix: str,
    vocab_size: int,
    model_type: str,
) -> Path:
    """
    Train an HF `tokenizers` BPE or Unigram model with SentencePiece-equivalent
    whitespace handling (Metaspace `▁` marker), so its output is directly
    comparable to the SentencePiece-engine runs.

    Normalizer pipeline: whitespace collapse → NFD → Lowercase → StripAccents.
    The corpus is already pre-normalized upstream, so these steps are no-ops
    at training time. They are baked into the serialized tokenizer JSON so
    that inference is self-contained — callers do not need to pre-normalize
    input, matching the contract of the HF `tokenizers` library. Whitespace
    collapse is applied first because `Metaspace` only splits on plain spaces:
    without it an embedded `\\n` adjacent to a non-space character can get
    merged into a trained piece (e.g. `'.\\n'`), corrupting the `vocab.txt` export.

    Reserves the 5 BERT special tokens as the first vocab ids, same as the
    SentencePiece engine.
    """
    trainer: BpeTrainer | UnigramTrainer
    if model_type == "bpe":
        tokenizer = Tokenizer(BPE(unk_token=UNK))
        trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=BERT_SPECIAL_TOKENS)
    elif model_type == "unigram":
        tokenizer = Tokenizer(Unigram())
        trainer = UnigramTrainer(
            vocab_size=vocab_size, special_tokens=BERT_SPECIAL_TOKENS, unk_token=UNK
        )
    else:
        raise ValueError(f"Unsupported model_type for HF tokenizers engine: {model_type!r}")

    tokenizer.normalizer = Sequence([Replace(Regex(r"\s+"), " "), NFD(), Lowercase(), StripAccents()])
    # Metaspace() defaults to prepend_scheme="always" (tokenizers==0.23.1),
    # matching SentencePiece's add_prefix_space behavior — no need to set it explicitly.
    tokenizer.pre_tokenizer = Metaspace()
    tokenizer.decoder = MetaspaceDecoder()

    tokenizer.train([str(p) for p in corpus_parts], trainer=trainer)

    output_path = output_dir / f"{file_prefix}.json"
    tokenizer.save(str(output_path))
    return output_path


def load_hf_tokenizer(tokenizer_path: Path) -> Tokenizer:
    """Load a trained HF `tokenizers` model for tokenizing held-out text."""
    return Tokenizer.from_file(str(tokenizer_path))


def tokenize_hf_tokenizer(tokenizer: Tokenizer, text: str) -> list[str]:
    """Tokenize a line of text into pieces (e.g. for fragmentation eval)."""
    return tokenizer.encode(text).tokens


def read_hf_tokenizer_vocab(tokenizer_path: Path) -> list[tuple[str, float | None]]:
    """
    Read back the trained tokenizer's vocab as ordered (piece, score) pairs.

    Unigram models store a real log-probability score per piece (mirrors
    SentencePiece's `.vocab` score column). BPE has no per-piece score — only
    an ordered `merges` list — so its score is always `None`.
    """
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = tokenizer.get_vocab()
    pieces_by_id = [piece for piece, _ in sorted(vocab.items(), key=lambda item: item[1])]

    model = json.loads(tokenizer.to_str())["model"]
    if model["type"] == "Unigram":
        scores_by_piece = dict(model["vocab"])
        return [(piece, scores_by_piece.get(piece)) for piece in pieces_by_id]
    return [(piece, None) for piece in pieces_by_id]
