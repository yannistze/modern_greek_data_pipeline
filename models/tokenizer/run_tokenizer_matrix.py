"""
Train SentencePiece- and HF-tokenizers-based BPE/Unigram vocabularies on the
stratified Modern Greek corpus, across a fixed set of (engine, model_type,
sample_doc_count) stages x vocab_size, then evaluate each against held-out
text (sources excluded from training, see corpus_lib.held_out).

Stages (each x {35000, 50000, 75000} vocab sizes):
  1. Unigram (SentencePiece + HF tokenizers) at 100k/200k/250k docs — smaller
     samples first since Unigram's suffix array is the most memory-risky path.
  2. BPE (SentencePiece + HF tokenizers) at 100k/200k/250k/500k/1M/2M docs.
  3. HF tokenizers' BPE on the entire stratified corpus (no sampling) —
     SentencePiece is excluded here since its trainer loads the full sentence
     array into memory up front and OOM'd at 4M docs, well below corpus scale.

Each run writes to its own
`output_dir/<engine>_<model_type>_<vocab_size>_<sample_doc_count|full>/`,
containing the engine's native output (`.model`/`.vocab` or `tokenizer.json`)
plus a GreekBERT-style flat `wordpiece_vocab.txt` for direct comparison.

Evaluation writes one `evaluation.json` (overall + per-held-out-source
fragmentation stats per run) to `output_dir`. Lower tokens_per_word/
tokens_per_char means less fragmentation.
"""

import argparse
import os
from pathlib import Path

from tqdm.auto import tqdm

from corpus_lib import decompress_corpus, download_corpus, sample_corpus
from tokenizer.evaluation import evaluate_matrix
from tokenizer.run import run_one

# models/ package root — download_corpus persists to <MODELS_DIR>/data/ so a
# downloaded corpus survives between invocations instead of living in a temp dir.
MODELS_DIR = Path(__file__).resolve().parent.parent

# This matrix trains on the stratified SentencePiece-training sample written by
# bert_vocabulary_corpus.ipynb. A future BERT-pretraining script would pass its
# own corpus_name/corpus_glob to the same download_corpus function.
CORPUS_NAME = "bert_vocabulary_corpus"
CORPUS_GLOB = f"{CORPUS_NAME}/stratified_sampling/stratified_corpus/*.txt.zst"

VOCAB_SIZES = [35_000, 50_000, 75_000]
SAMPLE_SEED = 42

# (engine, model_type, sample_doc_count) stages, run in this order.
# sample_doc_count=None means "train on the entire corpus, no sampling".
UNIGRAM_SAMPLE_DOC_COUNTS = [100_000, 200_000, 250_000]
BPE_SAMPLE_DOC_COUNTS = [100_000, 200_000, 250_000, 500_000, 1_000_000, 2_000_000]
STAGES = (
    [
        (engine, "unigram", sample_doc_count)
        for sample_doc_count in UNIGRAM_SAMPLE_DOC_COUNTS
        for engine in ("sentencepiece", "hf_tokenizers")
    ]
    + [
        (engine, "bpe", sample_doc_count)
        for sample_doc_count in BPE_SAMPLE_DOC_COUNTS
        for engine in ("sentencepiece", "hf_tokenizers")
    ]
    + [("hf_tokenizers", "bpe", None)]
)

# 1.0, not SentencePiece's CJK-tuned 0.9995 default — Modern Greek's small
# alphabet (~24 letters + accents/digits/punctuation) should all enter the
# alphabet rather than risk excluding a rare-but-legitimate character as <unk>.
CHARACTER_COVERAGE = 1.0


def run_matrix(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # All available CPUs for both engines — SentencePiece via num_threads,
    # HF tokenizers via its rayon pool's own "unset = all cores" default.
    num_threads = os.cpu_count() or 1

    missing = [name for name in ("HF_REPO_ID", "HF_TOKEN") if name not in os.environ]
    if missing:
        raise SystemExit(f"Missing required environment variable(s): {', '.join(missing)}.")
    repo_id = os.environ["HF_REPO_ID"]
    token = os.environ["HF_TOKEN"]

    # Cache-aware: skips files already present/unchanged locally, so this is
    # cheap to call even when models/data/ is already populated.
    stratified_corpus_dir, downloaded_parts, held_out_corpus_dir, held_out_parts = download_corpus(
        repo_id,
        token,
        MODELS_DIR,
        corpus_name=CORPUS_NAME,
        corpus_glob=CORPUS_GLOB,
    )
    print(f"Downloaded {len(downloaded_parts)} corpus parts:")
    for part_path in downloaded_parts:
        print(f"  {part_path}")
    print(f"Downloaded {len(held_out_parts)} held-out eval parts (not used for training):")
    for part_path in held_out_parts:
        print(f"  {part_path}")

    corpus_parts = decompress_corpus(stratified_corpus_dir)
    held_out_decompressed_parts = decompress_corpus(held_out_corpus_dir)

    # One sample per distinct sample_doc_count used by any stage, reused
    # across every (engine, model_type) combo at that size — sampling streams
    # the full decompressed corpus once, so it's drawn once per size rather
    # than once per run.
    sample_doc_counts = sorted({s[2] for s in STAGES if s[2] is not None})
    sampled_corpus_paths = {
        sample_doc_count: sample_corpus(
            corpus_parts=corpus_parts,
            doc_count=sample_doc_count,
            output_path=MODELS_DIR / "data" / f"sampled_corpus_{sample_doc_count}.txt",
            seed=SAMPLE_SEED,
        )
        for sample_doc_count in sample_doc_counts
    }
    for sample_doc_count, sampled_corpus_path in sampled_corpus_paths.items():
        print(f"Sampled {sample_doc_count:,} docs to {sampled_corpus_path}")

    combos = [
        (engine, model_type, vocab_size, sample_doc_count)
        for engine, model_type, sample_doc_count in STAGES
        for vocab_size in VOCAB_SIZES
    ]
    for engine, model_type, vocab_size, sample_doc_count in tqdm(
        combos, desc="Training matrix", unit="run"
    ):
        run_corpus_parts = (
            corpus_parts if sample_doc_count is None else [sampled_corpus_paths[sample_doc_count]]
        )
        run_one(
            engine,
            model_type,
            vocab_size,
            sample_doc_count,
            SAMPLE_SEED,
            CHARACTER_COVERAGE,
            run_corpus_parts,
            output_dir,
            num_threads,
        )

    result_path = evaluate_matrix(output_dir, held_out_decompressed_parts)
    print(f"Wrote evaluation results to {result_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR / "runtime",
        help="Directory to write each run's subfolder to (default: models/runtime/)",
    )

    args = parser.parse_args()

    run_matrix(output_dir=args.output_dir)
