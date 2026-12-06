import json
from pathlib import Path

from tokenizer.special_tokens import BERT_SPECIAL_TOKENS, CLS, MASK, PAD, SEP, UNK


def to_wordpiece_pieces(pieces_with_scores: list[tuple[str, float | None]]) -> list[str]:
    """
    Convert a SentencePiece/BPE/Unigram piece list into flat WordPiece-style
    tokens, following the GreekBERT `create_new_vocabulary.py` convention:

    - SentencePiece's `▁` word-start marker is stripped (the piece becomes a
      normal word-initial token, as WordPiece expects).
    - Every other piece (a subword continuation) gets a `##` prefix.
    - BERT special tokens are passed through unchanged, never split or prefixed.
    """
    special = set(BERT_SPECIAL_TOKENS)
    return [
        piece if piece in special else piece[1:] if piece.startswith("▁") else f"##{piece}"
        for piece, _score in pieces_with_scores
    ]


def export_wordpiece_vocab(
    pieces_with_scores: list[tuple[str, float | None]], output_path: Path
) -> Path:
    """Write the WordPiece-converted piece list, one per line, to `output_path`."""
    wordpiece_vocab = to_wordpiece_pieces(pieces_with_scores)
    output_path.write_text("\n".join(wordpiece_vocab) + "\n", encoding="utf-8")
    return output_path


def write_bert_tokenizer_files(
    pieces_with_scores: list[tuple[str, float | None]], run_dir: Path
) -> None:
    """
    Write `vocab.txt` + `tokenizer_config.json` + `special_tokens_map.json` to
    `run_dir`, the exact filenames/fields `BertTokenizer.from_pretrained` (and
    `AutoTokenizer`, via `tokenizer_class`) expect — so the run directory is a
    complete, loadable HF tokenizer repo on its own, not just a raw vocab dump.
    """
    wordpiece_vocab = to_wordpiece_pieces(pieces_with_scores)
    (run_dir / "vocab.txt").write_text("\n".join(wordpiece_vocab) + "\n", encoding="utf-8")

    special_tokens_map = {
        "pad_token": PAD,
        "unk_token": UNK,
        "cls_token": CLS,
        "sep_token": SEP,
        "mask_token": MASK,
    }
    (run_dir / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map, indent=2) + "\n", encoding="utf-8"
    )

    tokenizer_config = {
        "tokenizer_class": "BertTokenizer",
        "do_lower_case": True,  # matches training preprocessing — ensures inference input is lowercased
        "strip_accents": True,  # matches training preprocessing — ensures inference input is accent-stripped
        "clean_text": True,
        "model_max_length": 512,
        **special_tokens_map,
    }
    (run_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8"
    )


def write_vocab_file(pieces_with_scores: list[tuple[str, float | None]], output_path: Path) -> Path:
    """
    Write a SentencePiece-style `.vocab` file: one `piece\\tscore` line per
    piece, matching the format SentencePiece itself writes when
    `vocabulary_output_piece_score=True` (its default).

    Pieces with no score (HF BPE, which has no per-piece score — only an
    ordered `merges` list) get an empty score column.
    """
    lines = [
        f"{piece}\t{score}" if score is not None else f"{piece}\t"
        for piece, score in pieces_with_scores
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
