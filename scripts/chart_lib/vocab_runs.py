"""Constants and loaders shared by the charts of the trained vocabularies (training matrix, training time, fragmentation
and the WordPiece bar charts): the vocabulary sizes, training-sample sizes, implementation styles and the readers of a
run's `run_config.json` and of an `evaluation.json`."""

import json
import os
import re

# Only `vocab_size_panels` needs plotly, so the rest of the module can be used without it.

VOCAB_SIZES = [35_000, 50_000, 75_000]
FULL_CORPUS_DOCS = (
    7_530_627  # documents counted in the 122 training .zst parts (full-corpus x-position)
)

# `sample_doc_count` of a run (None = the entire stratified corpus) -> short label, in increasing order.
SAMPLE_LABELS = {
    100_000: "100k",
    200_000: "200k",
    250_000: "250k",
    500_000: "500k",
    1_000_000: "1M",
    2_000_000: "2M",
    None: "Full",
}

# <engine>_<bpe|unigram>_<vocabulary size>_<documents or "full">, the name of a run folder and of its results.
RUN_NAME = re.compile(r"^(sentencepiece|hf_tokenizers)_(bpe|unigram)_(\d+)_(\d+|full)$")

NAVY, TEAL = "#143F5B", "#3A7D8C"
# engine -> (label, colour, marker): colour and marker show the implementation, the dash shows the algorithm.
IMPLEMENTATIONS = {
    "hf_tokenizers": ("HF tokenizers", NAVY, "circle"),
    "sentencepiece": ("SentencePiece", TEAL, "diamond"),
}
ALGORITHMS = {"bpe": ("BPE", "solid"), "unigram": ("Unigram", "dash")}
# (engine, model type) -> (label, colour, marker, dash), in the order of the line labels of the charts.
SERIES = {
    (engine, model_type): (
        f"{IMPLEMENTATIONS[engine][0]} {ALGORITHMS[model_type][0]}",
        *IMPLEMENTATIONS[engine][1:],
        ALGORITHMS[model_type][1],
    )
    for engine, model_type in (
        ("hf_tokenizers", "bpe"),
        ("sentencepiece", "bpe"),
        ("sentencepiece", "unigram"),
        ("hf_tokenizers", "unigram"),
    )
}


def parse_run_name(name: str) -> tuple[str, str, int, str]:
    """(engine, model type, vocabulary size, training sample) of a run name; the sample is a document count or "full"."""
    match = RUN_NAME.match(name)
    if match is None:
        raise ValueError(f"Not a run name: {name!r}")
    engine, model_type, vocab_size, sample = match.groups()
    return engine, model_type, int(vocab_size), sample


def load_evaluation(path: str) -> dict[str, dict]:
    """The overall results of an evaluation file (a list of {"run", "overall", ...}) by run name."""
    with open(path, encoding="utf-8") as fh:
        return {result["run"]: result["overall"] for result in json.load(fh)}


def read_run_configs(runtime_dir: str) -> dict[str, dict]:
    """The `run_config.json` of every run folder of `runtime_dir`, by folder name."""
    configs = {}
    for name in sorted(os.listdir(runtime_dir)):
        config_path = os.path.join(runtime_dir, name, "run_config.json")
        if os.path.isfile(config_path):
            with open(config_path, encoding="utf-8") as fh:
                configs[name] = json.load(fh)
    return configs


def load_runs(runtime_dir: str) -> list[dict]:
    """One record per run: implementation, algorithm, vocabulary size, training size, minutes, tokens per word."""
    evaluation = load_evaluation(os.path.join(runtime_dir, "evaluation.json"))
    runs = []
    for name, config in read_run_configs(runtime_dir).items():
        sample = config["sample_doc_count"]
        runs.append(
            {
                "engine": config["engine"],
                "model_type": config["model_type"],
                "vocab_size": config["vocab_size_requested"],
                "docs": sample if sample is not None else FULL_CORPUS_DOCS,
                "sample_label": SAMPLE_LABELS[sample],
                "minutes": config["train_seconds"] / 60,
                "tokens_per_word": evaluation[name]["tokens_per_word"],
            }
        )
    return runs


def vocab_size_panels():
    """A figure with one panel per vocabulary size (35k / 50k / 75k), sharing the y-axis."""
    from plotly.subplots import make_subplots

    return make_subplots(
        rows=1,
        cols=len(VOCAB_SIZES),
        shared_yaxes=True,
        horizontal_spacing=0.03,
        subplot_titles=[f"{v // 1000}k Vocabulary" for v in VOCAB_SIZES],
    )
