"""
Upload the run's progress log, checkpoints and milestones to the BERT model repo.

Anyone can then read how training is going, and the run can start again from the Hub if the work folder is lost
(pretraining.prepare takes the newest checkpoint back). Each run has a folder in the repo, named like the run folder
(the tokenizer it trains with); the tokenizers themselves are in tokenizers/:

    runs/<run>/logs/        progress.log, metrics.jsonl, run.json, usage.json
    runs/<run>/checkpoints/ every step-N.pt, with the optimizer state, and step-N.json saying what it is (the work
                            folder keeps only the newest three)
    runs/<run>/milestones/  model only, in the Hugging Face layout, one folder at every tenth of the text
    (every checkpoint, milestone and model says in its training.json / step-N.json: step, pool, share of the text
    done, pass, GPU-hours, whether training was finished, and the run's fingerprint)
    runs/<run>/model/       the newest model with its tokenizer, rewritten at each checkpoint; the finished model
                            once training is complete

Checkpoints and milestones are never overwritten or deleted, so only those not on the Hub yet are sent. Training
starts this in the background after each checkpoint; the job script runs it once more at the end, with --squash to
collapse the repo's history into one commit.

    python -m pretraining.hub --output-dir DIR [--squash]

Environment: HF_TOKEN and HF_BERT_REPO_ID (the repo is created, private, if it does not exist).
"""

import argparse
import os
import sys
from pathlib import Path

# pretraining/lib/ links to the notebooks' Hub helpers, which import each other as `lib.*`.
sys.path.append(str(Path(__file__).resolve().parent))

from lib.hf_utils import hf_ensure_repo, hf_login, hf_squash_history, upload_files

REPO_TYPE = "model"


def upload(repo_id: str, output_dir: Path, squash: bool) -> None:
    checkpoints = sorted((output_dir / "checkpoints").glob("step-*.pt"))
    if not checkpoints:
        raise SystemExit(f"no checkpoint in {output_dir / 'checkpoints'}")

    run = f"runs/{output_dir.name}"
    milestones = output_dir / "milestones"
    final = [  # written under a ".tmp" name first, so a folder without it is complete
        path
        for path in sorted(milestones.rglob("*"))
        if path.is_file()
        and not any(part.endswith(".tmp") for part in path.relative_to(milestones).parts)
    ]
    api = hf_ensure_repo(repo_id, private=True, repo_type=REPO_TYPE)
    on_hub = set(api.list_repo_files(repo_id, repo_type=REPO_TYPE))
    pairs = [  # the description first, so the Hub never has a checkpoint without it
        (path, f"{run}/checkpoints/{path.name}")
        for checkpoint in checkpoints
        for path in (checkpoint.with_suffix(".json"), checkpoint)
        if path.exists()
    ]
    pairs += [
        (path, f"{run}/milestones/{path.relative_to(milestones).as_posix()}") for path in final
    ]
    pairs = [pair for pair in pairs if pair[1] not in on_hub]
    pairs += [
        (output_dir / name, f"{run}/logs/{name}")  # these change, so they are always sent
        for name in ("progress.log", "metrics.jsonl", "run.json", "usage.json")
        if (output_dir / name).exists()
    ]
    if (model := output_dir / "model").is_dir():
        pairs += [
            (path, f"{run}/model/{path.relative_to(model).as_posix()}")
            for path in sorted(model.rglob("*"))
            if path.is_file()
        ]
    upload_files(repo_id, pairs, private=True, repo_type=REPO_TYPE)
    if squash:
        hf_squash_history(repo_id, private=True, repo_type=REPO_TYPE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="the run folder, named after its tokenizer"
    )
    parser.add_argument("--squash", action="store_true", help="afterwards, squash the history")
    args = parser.parse_args()

    if not (repo_id := os.environ.get("HF_BERT_REPO_ID")):
        raise SystemExit("HF_BERT_REPO_ID is not set")
    hf_login()
    upload(repo_id, args.output_dir, args.squash)
