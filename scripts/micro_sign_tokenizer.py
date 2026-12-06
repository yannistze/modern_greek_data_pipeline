"""
Make the tokenizer to publish with a trained BPE vocabulary, with the micro sign mapped to the Greek letter mu.

The corpus contains the micro sign (U+00B5) in places where the Greek small letter mu (U+03BC) belongs (Section 3.5.3 of
the dissertation). The stored corpus is not rewritten. Instead the mapping is a normalizer of the tokenizer that is
published with the model: pretraining tokenizes the corpus with this tokenizer, and fine-tuning and inference get the
same mapping.

Given the exported vocabulary of a run (the `vocab.txt` written by run_tokenizer_matrix.py, whose pieces are already
WordPiece-style) the script writes to a new folder:

    vocab.txt                the vocabulary, copied unchanged (the micro-sign pieces stay but are never produced)
    tokenizer.json           WordPiece with the normalizer: micro sign -> mu, then BERT's own normalization (clean-up,
                             lowercasing, accent stripping) and BERT's punctuation splitting; [CLS] and [SEP] are added
                             around a sequence as BertTokenizer does
    tokenizer_config.json    names the generic fast tokenizer class (see below)
    special_tokens_map.json  [PAD] [UNK] [CLS] [SEP] [MASK]

Apart from the mapping the tokenizer is identical to `BertTokenizer(vocab.txt, do_lower_case=True, strip_accents=True)`,
the tokenizer used to evaluate every vocabulary in vocab_selection_analysis.py; `--check` verifies this.

Loading: use `AutoTokenizer.from_pretrained(folder)`. The configuration names `PreTrainedTokenizerFast` because
`BertTokenizer` rebuilds its pipeline from `vocab.txt` (transformers 5) or ignores `tokenizer.json` (its slow class in
transformers 4), and would drop the mapping. A `BertTokenizer` built directly from `vocab.txt` does not map the micro
sign; text passed to it has to be mapped by the caller.

Usage (run from the repository root):
    uv run --project scripts python scripts/micro_sign_tokenizer.py RUN_DIR_OR_VOCAB_TXT OUTPUT_DIR \\
        [--max-length N] [--check]

`--max-length` (default 512) is only the default truncation length stored in `tokenizer_config.json`; it does not limit
the model, whose maximum sequence length is set in the model configuration. Set it to the pretraining sequence length.

`--check` loads the result with `AutoTokenizer` (`transformers`, part of the scripts environment) and confirms that
  * a word with the micro sign and the same word with the mu give identical ids, and
  * on every piece of the vocabulary (with and without the micro sign in place of the mu) the tokenizer gives the ids
    of `BertTokenizer(vocab.txt)` for the text with the micro sign mapped, so the mapping is the only difference.
OUTPUT_DIR must be a different folder from the one holding the vocabulary; nothing is written next to the input.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

MICRO_SIGN = "µ"  # micro sign
GREEK_SMALL_MU = "μ"  # Greek small letter mu
PAD, UNK, CLS, SEP, MASK = "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"
SPECIAL_TOKENS_MAP = {
    "pad_token": PAD,
    "unk_token": UNK,
    "cls_token": CLS,
    "sep_token": SEP,
    "mask_token": MASK,
}


def build_tokenizer(vocab_path: Path) -> Tokenizer:
    pieces = [line.rstrip("\n") for line in vocab_path.open(encoding="utf-8")]
    vocab = {piece: i for i, piece in enumerate(pieces)}
    missing = [t for t in (PAD, UNK, CLS, SEP, MASK) if t not in vocab]
    assert not missing, f"{vocab_path} lacks the special tokens {missing}"
    tokenizer = Tokenizer(
        models.WordPiece(
            vocab, unk_token=UNK, continuing_subword_prefix="##", max_input_chars_per_word=100
        )
    )
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.Replace(MICRO_SIGN, GREEK_SMALL_MU),
            normalizers.BertNormalizer(
                clean_text=True, handle_chinese_chars=True, strip_accents=True, lowercase=True
            ),
        ]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{CLS} $A {SEP}",
        pair=f"{CLS} $A {SEP} $B:1 {SEP}:1",
        special_tokens=[(CLS, vocab[CLS]), (SEP, vocab[SEP])],
    )
    tokenizer.decoder = decoders.WordPiece(prefix="##")
    return tokenizer


def write_tokenizer(vocab_path: Path, output_dir: Path, model_max_length: int = 512) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(vocab_path, output_dir / "vocab.txt")
    build_tokenizer(vocab_path).save(str(output_dir / "tokenizer.json"))
    (output_dir / "special_tokens_map.json").write_text(
        json.dumps(SPECIAL_TOKENS_MAP, indent=2) + "\n", encoding="utf-8"
    )
    # `model_max_length` is only the default length of `tokenizer(..., truncation=True)`; it does not limit the model,
    # whose maximum sequence length is `max_position_embeddings` in the model configuration.
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": model_max_length,
        **SPECIAL_TOKENS_MAP,
    }
    (output_dir / "tokenizer_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )


def check(output_dir: Path) -> None:
    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    vocab_file = str(output_dir / "vocab.txt")
    # The reference is the tokenizers-backed BertTokenizer, the one that scores the vocabularies in
    # vocab_selection_analysis.py: `BertTokenizer` in transformers 5, `BertTokenizerFast` in transformers 4. (The slow
    # Python `BertTokenizer` of transformers 4 differs from it on unassigned code points such as U+0380.)
    if int(transformers.__version__.split(".")[0]) >= 5:
        reference = transformers.BertTokenizer(
            vocab=vocab_file, do_lower_case=True, strip_accents=True
        )
    else:
        reference = transformers.BertTokenizerFast(  # type: ignore[attr-defined]  # transformers 4 only
            vocab_file=vocab_file, do_lower_case=True, strip_accents=True
        )

    word, micro_word = "με μια τμημα", "µε µια τµηµα"
    assert tokenizer(word)["input_ids"] == tokenizer(micro_word)["input_ids"], (
        "micro sign and mu differ"
    )
    assert tokenizer.unk_token_id not in tokenizer(micro_word)["input_ids"], (
        "[UNK] for the micro sign"
    )

    pieces = [
        p[2:] if p.startswith("##") else p
        for p in output_dir.joinpath("vocab.txt").read_text(encoding="utf-8").split("\n")
        if p
    ]
    units = sorted({p for p in pieces if not p.startswith("[")} | {"Μικρό", "ΜΕ", "Ελλάδα"})
    mapped = [
        u.replace(MICRO_SIGN, GREEK_SMALL_MU) for u in units
    ]  # some pieces contain the micro sign themselves
    with_micro = [u.replace(GREEK_SMALL_MU, MICRO_SIGN) for u in units]
    different = 0
    for start in range(0, len(units), 20000):
        batch, batch_mapped = units[start : start + 20000], mapped[start : start + 20000]
        batch_micro = with_micro[start : start + 20000]
        expected = reference(batch_mapped, add_special_tokens=False)[
            "input_ids"
        ]  # BertTokenizer on the mapped text
        assert tokenizer(batch, add_special_tokens=False)["input_ids"] == expected, (
            "differs from BertTokenizer"
        )
        assert tokenizer(batch_micro, add_special_tokens=False)["input_ids"] == expected, (
            "micro sign is not mapped"
        )
        different += sum(
            a != b
            for a, b in zip(
                reference(batch_micro, add_special_tokens=False)["input_ids"],
                expected,
                strict=False,
            )
        )
    assert (
        tokenizer("a")["input_ids"][0] == tokenizer.cls_token_id
        and tokenizer("a")["input_ids"][-1] == tokenizer.sep_token_id
    )
    print(
        f"check passed: {len(units):,} units agree with BertTokenizer on the mapped text and the micro-sign variants map to "
        f"the same ids; BertTokenizer alone differs on {different:,} of the micro-sign variants"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "vocabulary", type=Path, help="a run folder holding vocab.txt, or a vocab.txt"
    )
    parser.add_argument("output_dir", type=Path, help="a new folder for the tokenizer files")
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="default truncation length written to tokenizer_config.json (default: 512, BERT's); "
        "set it to the sequence length of the model",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the result against BertTokenizer (needs transformers)",
    )
    arguments = parser.parse_args()
    vocab = (
        arguments.vocabulary / "vocab.txt"
        if arguments.vocabulary.is_dir()
        else arguments.vocabulary
    )
    if arguments.output_dir.resolve() == vocab.resolve().parent:
        sys.exit("OUTPUT_DIR must be a different folder from the one holding the vocabulary")
    write_tokenizer(vocab, arguments.output_dir, arguments.max_length)
    print(f"Wrote the tokenizer to {arguments.output_dir}")
    if arguments.check:
        check(arguments.output_dir)
