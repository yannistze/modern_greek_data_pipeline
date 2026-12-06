"""
Evaluate trained vocabularies' fragmentation against held-out text (sources
excluded from training, see corpus_lib.held_out) that none of them saw during
training.
"""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm.auto import tqdm

from tokenizer.engine_hf_tokenizers import load_hf_tokenizer, tokenize_hf_tokenizer
from tokenizer.engine_sentencepiece import load_sentencepiece, tokenize_sentencepiece
from tokenizer.fragmentation import FragmentationStats, score_line


def _source_from_part_path(part_path: Path) -> str:
    """E.g. `hellenic_parliament_laws_stratified_part0000.txt` -> `hellenic_parliament_laws`."""
    return part_path.name.split("_stratified_part")[0]


def _iter_held_out_lines(held_out_parts: list[Path]) -> list[tuple[str, str]]:
    """Return (source, paragraph) pairs for every non-empty paragraph in the held-out corpus."""
    lines = []
    for part_path in held_out_parts:
        source = _source_from_part_path(part_path)
        text = part_path.read_text(encoding="utf-8")
        for paragraph in text.split("\n\n"):
            paragraph = paragraph.strip()
            if paragraph:
                lines.append((source, paragraph))
    return lines


def _tokenize_fn(engine: str, model_path: Path):
    if engine == "sentencepiece":
        processor = load_sentencepiece(model_path)
        return lambda text: tokenize_sentencepiece(processor, text)
    if engine == "hf_tokenizers":
        tokenizer = load_hf_tokenizer(model_path)
        return lambda text: tokenize_hf_tokenizer(tokenizer, text)
    raise ValueError(f"Unknown engine: {engine!r}")


def evaluate_run(run_dir: Path, held_out_lines: list[tuple[str, str]]) -> dict:
    """Score one run's trained vocabulary against every held-out paragraph."""
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    engine = config["engine"]
    file_prefix = f"modern_greek_{run_dir.name}"
    model_path = run_dir / (
        f"{file_prefix}.model" if engine == "sentencepiece" else f"{file_prefix}.json"
    )
    tokenize = _tokenize_fn(engine, model_path)

    by_source: dict[str, FragmentationStats] = defaultdict(lambda: FragmentationStats(0, 0, 0, 0))
    overall = FragmentationStats(0, 0, 0, 0)

    for source, line in held_out_lines:
        stats = score_line(line, tokenize(line))
        by_source[source] = by_source[source] + stats
        overall = overall + stats

    return {
        "run": run_dir.name,
        "overall": overall.as_dict(),
        "by_source": {source: stats.as_dict() for source, stats in sorted(by_source.items())},
    }


def evaluate_matrix(output_dir: Path, held_out_parts: list[Path]) -> Path:
    """
    Evaluate every trained run in `output_dir` and write one `evaluation.json`.

    Threaded, not multiprocess: both SentencePieceProcessor.encode and HF
    tokenizers' Tokenizer.encode release the GIL (C++/Rust bindings), so
    threads parallelize without each run paying to re-import the libraries.
    """
    held_out_lines = _iter_held_out_lines(held_out_parts)
    print(f"Loaded {len(held_out_lines)} held-out paragraphs from {len(held_out_parts)} parts")

    run_dirs = sorted(p.parent for p in output_dir.glob("*/run_config.json"))

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
        results = list(
            tqdm(
                pool.map(lambda run_dir: evaluate_run(run_dir, held_out_lines), run_dirs),
                total=len(run_dirs),
                desc="Evaluating runs",
                unit="run",
            )
        )

    result_path = output_dir / "evaluation.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    for result in sorted(results, key=lambda r: r["overall"]["tokens_per_word"]):
        overall = result["overall"]
        print(
            f"[{result['run']}] tokens/word={overall['tokens_per_word']:.3f} "
            f"tokens/char={overall['tokens_per_char']:.3f} unk_rate={overall['unk_rate']:.5f}"
        )

    return result_path
