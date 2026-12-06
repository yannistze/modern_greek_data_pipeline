"""
Download everything the training jobs need from the Hub into one folder.

    DIR/corpus                        the bert_pretrain files and bert_pretrain_index/, from the corpus repo
    DIR/tokenizers/                   the two selected tokenizers, one folder each, from tokenizers/ in the BERT repo
    DIR/runs/bert-base-<tokenizer>/   for each tokenizer, the newest checkpoint and logs of an earlier run, from the
                                      same folder in the BERT repo, only if it has no checkpoint yet (so a lost work
                                      folder does not lose a run)

    python -m pretraining.prepare --base-dir DIR

Run it again after an interruption: files that are already complete are not downloaded again. Nothing is
checked beyond sizes here; each piece is checked against its fingerprint when training reads it.

Environment: HF_TOKEN, HF_CORPUS_REPO_ID and HF_BERT_REPO_ID.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
from tokenizers import Tokenizer

# pretraining/lib/ links to the notebooks' Hub helpers, which import each other as `lib.*`.
sys.path.append(str(Path(__file__).resolve().parent))

from lib.hf_utils import hf_login, hf_repo_id

# The corpus files to train on, the index, and the plenary sessions that evaluation reads.
CORPUS_PATTERNS = ["data/**/bert_pretrain/*", "bert_pretrain_index/*"]
EVAL_SOURCE = "hellenic_parliament_plenary_sessions"
# The selected tokenizers: a folder each in the BERT repo. The run that trains with one is named bert-base-<tokenizer>.
TOKENIZERS = ["wordpiece-50k", "wordpiece-75k"]
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
]
DOWNLOADS = 16  # files at the same time


def download_corpus(repo_id: str, corpus_dir: Path) -> None:
    snapshot_download(
        repo_id,
        repo_type="dataset",
        allow_patterns=CORPUS_PATTERNS,
        local_dir=corpus_dir,
        max_workers=DOWNLOADS,
    )
    index = json.loads((corpus_dir / "bert_pretrain_index/index.json").read_text())
    wrong = [
        entry["path"]
        for entry in index["files"]
        if not (corpus_dir / entry["path"]).is_file()
        or (corpus_dir / entry["path"]).stat().st_size != entry["bytes"]
    ]
    if wrong:
        raise SystemExit(
            f"{len(wrong)} files are missing or incomplete, e.g. {wrong[:3]}; run again"
        )
    if not list(corpus_dir.glob(f"data/{EVAL_SOURCE}/*/bert_pretrain/*.txt.zst")):
        raise SystemExit(f"no {EVAL_SOURCE} files: training would have no evaluation set")
    print(f"corpus: {len(index['files']):,} files as in the index, plus the evaluation files")


def download_tokenizers(repo_id: str, base_dir: Path) -> None:
    snapshot_download(
        repo_id,
        repo_type="model",
        allow_patterns=[
            f"tokenizers/{name}/{file}" for name in TOKENIZERS for file in TOKENIZER_FILES
        ],
        local_dir=base_dir,
    )
    tokenizers_dir = base_dir / "tokenizers"
    for name in TOKENIZERS:
        missing = [file for file in TOKENIZER_FILES if not (tokenizers_dir / name / file).is_file()]
        if missing:
            raise SystemExit(f"{repo_id}/{name} lacks {missing}")
        tokenizer = Tokenizer.from_file(str(tokenizers_dir / name / "tokenizer.json"))
        print(
            f"tokenizer {name}: {tokenizer.get_vocab_size():,} tokens, {type(tokenizer.model).__name__}"
        )


def restore_runs(repo_id: str, base_dir: Path) -> None:
    runs_dir = base_dir / "runs"
    names = [
        f"bert-base-{n}"
        for n in TOKENIZERS
        if not list((runs_dir / f"bert-base-{n}" / "checkpoints").glob("step-*.pt"))
    ]
    if not names:
        print("runs: checkpoints are already here, nothing taken from the Hub")
        return
    try:
        files = HfApi().list_repo_files(repo_id, repo_type="model")
    except RepositoryNotFoundError:
        print("runs: the BERT repo does not exist on the Hub yet")
        return
    patterns = []
    for name in names:  # the Hub keeps every checkpoint; only the newest is needed to continue
        newest = sorted(
            f for f in files if f.startswith(f"runs/{name}/checkpoints/step-") and f.endswith(".pt")
        )[-1:]
        patterns += [f"runs/{name}/logs/*", *newest]
    snapshot_download(repo_id, repo_type="model", allow_patterns=patterns, local_dir=base_dir)
    for name in names:
        logs = runs_dir / name / "logs"
        if logs.is_dir():
            for file in logs.glob("*"):
                shutil.move(file, runs_dir / name / file.name)
        found = sorted((runs_dir / name / "checkpoints").glob("step-*.pt"))
        print(
            f"run {name}: restored {found[-1].name}" if found else f"run {name}: nothing on the Hub"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    args = parser.parse_args()

    if not (bert_repo := os.environ.get("HF_BERT_REPO_ID")):
        raise SystemExit("HF_BERT_REPO_ID is not set")
    hf_login()
    download_corpus(hf_repo_id(), args.base_dir / "corpus")
    download_tokenizers(bert_repo, args.base_dir)
    restore_runs(bert_repo, args.base_dir)
