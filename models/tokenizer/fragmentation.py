import re
from dataclasses import dataclass

from tokenizer.special_tokens import UNK

# Splits on Unicode whitespace only. The held-out text is already normalized
# (corpus normalization pads every punctuation character with spaces, following
# GREEK-BERT's normalize_data.py), so punctuation marks are counted as separate
# "words", which is how BERT's basic tokenizer sees the text. Absolute
# tokens_per_word values are therefore lower than for raw running text.
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class FragmentationStats:
    """
    Compression/fragmentation metrics for one (engine, model_type, vocab_size)
    run against one held-out text sample.

    Lower tokens_per_word / tokens_per_char means less fragmentation — the
    vocabulary represents this text with fewer subword pieces, which is the
    standard proxy for tokenizer quality on unseen text (see e.g. "An
    Information-Theoretic Perspective on LLM Tokenizers").
    """

    num_words: int
    num_chars: int
    num_tokens: int
    num_unk: int

    @property
    def tokens_per_word(self) -> float:
        return self.num_tokens / self.num_words if self.num_words else float("nan")

    @property
    def tokens_per_char(self) -> float:
        return self.num_tokens / self.num_chars if self.num_chars else float("nan")

    @property
    def unk_rate(self) -> float:
        return self.num_unk / self.num_tokens if self.num_tokens else float("nan")

    def __add__(self, other: "FragmentationStats") -> "FragmentationStats":
        return FragmentationStats(
            num_words=self.num_words + other.num_words,
            num_chars=self.num_chars + other.num_chars,
            num_tokens=self.num_tokens + other.num_tokens,
            num_unk=self.num_unk + other.num_unk,
        )

    def as_dict(self) -> dict:
        return {
            "num_words": self.num_words,
            "num_chars": self.num_chars,
            "num_tokens": self.num_tokens,
            "num_unk": self.num_unk,
            "tokens_per_word": round(self.tokens_per_word, 4),
            "tokens_per_char": round(self.tokens_per_char, 4),
            "unk_rate": round(self.unk_rate, 6),
        }


def score_line(line: str, pieces: list[str]) -> FragmentationStats:
    """
    Score one line of held-out text against its already-tokenized pieces.

    `num_words`/`num_chars` are measured on the original line (the ground
    truth), `num_tokens`/`num_unk` on the tokenizer's output — so the ratio is
    genuinely "how many subwords did the tokenizer need", not an artifact of
    how the tokenizer itself splits whitespace.
    """
    words = [w for w in _WHITESPACE_RE.split(line) if w]
    return FragmentationStats(
        num_words=len(words),
        num_chars=len(line),
        num_tokens=len(pieces),
        num_unk=sum(1 for p in pieces if p == UNK),
    )
