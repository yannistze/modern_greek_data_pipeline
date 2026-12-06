from pathlib import Path

from datasets import load_dataset


def sample_corpus(
    corpus_parts: list[Path],
    doc_count: int,
    output_path: Path,
    seed: int,
    shuffle_buffer_size: int = 100_000,
) -> Path:
    """
    Sample `doc_count` documents across `corpus_parts` and write them to one
    shared file, `\\n\\n`-separated (matching `write_text_parts`'s convention
    in `bert_vocabulary_corpus.ipynb`).

    Both training engines train on this same sampled file, so the comparison
    is isolated to engine/algorithm differences rather than differing input.

    Streamed via `datasets.load_dataset(..., streaming=True)` with
    `sample_by="paragraph"` — never materializes more than
    `shuffle_buffer_size` documents in memory, regardless of corpus size.
    """
    dataset = load_dataset(
        "text",
        data_files=[str(p) for p in corpus_parts],
        sample_by="paragraph",
        streaming=True,
        split="train",
    )
    sampled = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer_size).take(doc_count)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_f:
        for row in sampled:
            out_f.write(row["text"] + "\n\n")

    return output_path
