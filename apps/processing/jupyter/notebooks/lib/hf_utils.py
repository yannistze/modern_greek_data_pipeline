"""Shared HuggingFace Hub utilities for upload notebooks."""

from __future__ import annotations

import concurrent.futures
import glob as _glob
import os
from pathlib import Path

from huggingface_hub import HfApi, login
from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
from tqdm.auto import tqdm

from lib.display import section

_UPLOAD_TIMEOUT_SECONDS = 600  # 10 minutes per file
_MAX_RETRIES = 3


def hf_login() -> None:
    """Authenticate with the Hub via ``HF_TOKEN``. Raises if the env var is unset."""
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is not set.")
    xet_high_perf = os.environ.get("HF_XET_HIGH_PERFORMANCE", "0")
    login(token=token)
    status = "enabled" if xet_high_perf == "1" else "disabled"
    section(
        "HuggingFace Hub Login", f"Authenticated successfully. hf_xet high-performance {status}."
    )


def hf_repo_id() -> str:
    """Return ``HF_CORPUS_REPO_ID`` from the environment. Raises if unset."""
    repo_id = os.environ.get("HF_CORPUS_REPO_ID", "")
    if not repo_id:
        raise RuntimeError("HF_CORPUS_REPO_ID environment variable is not set.")
    return repo_id


def hf_models_repo_id() -> str:
    """Return ``HF_MODELS_REPO_ID`` from the environment. Raises if unset."""
    repo_id = os.environ.get("HF_MODELS_REPO_ID", "")
    if not repo_id:
        raise RuntimeError("HF_MODELS_REPO_ID environment variable is not set.")
    return repo_id


def hf_ensure_repo(repo_id: str, *, private: bool, repo_type: str = "dataset") -> HfApi:
    """Create the repo if it doesn't exist and return the ``HfApi`` instance."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    return api


def hf_squash_history(
    repo_id: str,
    *,
    private: bool,
    repo_type: str = "dataset",
    commit_message: str | None = None,
) -> None:
    """
    Squash the repo's entire commit history into a single commit.

    Collapses every prior commit (including large file blobs no longer referenced
    by the latest tree) into one, shrinking the repo's storage footprint after a
    series of incremental uploads. Irreversible — the original commit history is
    not recoverable afterwards. If ``commit_message`` is omitted, huggingface_hub's
    own default message is used.
    """
    api = hf_ensure_repo(repo_id, private=private, repo_type=repo_type)
    kwargs = {"repo_id": repo_id, "repo_type": repo_type}
    if commit_message is not None:
        kwargs["commit_message"] = commit_message
    api.super_squash_history(**kwargs)
    section(
        "HuggingFace Hub Squash History",
        {"repo_id": repo_id, "commit_message": commit_message or "(default)"},
    )


def resolve_upload_pairs(
    uploads: list[dict],
) -> list[tuple[Path, str]]:
    """
    Expand a list of ``{"glob": ..., "hf_path": ...}`` specs into
    ``(local_path, path_in_repo)`` pairs.

    Subdirectory structure relative to the glob base directory is preserved
    under ``hf_path``.
    """
    pairs: list[tuple[Path, str]] = []

    for spec in uploads:
        pattern = spec["glob"]
        hf_path = spec["hf_path"].rstrip("/")

        matched = sorted(Path(p) for p in _glob.glob(pattern, recursive=True) if Path(p).is_file())

        if not matched:
            section(f"Glob: {pattern}", "No files matched — skipping.")
            continue

        section(f"Glob: {pattern}", "\n".join(str(f) for f in matched))

        prefix = pattern.split("*")[0]
        base_dir = Path(prefix) if prefix.endswith("/") else Path(prefix).parent
        for local_file in matched:
            try:
                relative = local_file.relative_to(base_dir)
            except ValueError:
                relative = Path(local_file.name)
            pairs.append((local_file, f"{hf_path}/{relative.as_posix()}"))

    return pairs


def upload_files(
    repo_id: str,
    pairs: list[tuple[Path, str]],
    *,
    private: bool,
    repo_type: str = "dataset",
) -> None:
    """
    Upload ``pairs`` of ``(local_path, path_in_repo)`` to a HuggingFace repo.

    Each file is uploaded individually via ``run_as_future`` with a 10-minute
    timeout per attempt. On timeout or error a fresh ``HfApi`` instance is created
    and the upload is retried up to ``_MAX_RETRIES`` times. This avoids stalled TCP
    connections hanging indefinitely and keeps hf_xet eventfd usage bounded (each
    future's Rust runtime tears down on completion).
    """
    api = hf_ensure_repo(repo_id, private=private, repo_type=repo_type)

    # Suppress all huggingface_hub progress bars (including hf_xet internal ones) —
    # each widget update opens a ZMQ socket that is never closed, exhausting the FD limit.
    # tqdm.std (imported as tqdm above) renders as plain text and is ZMQ-free.
    disable_progress_bars()
    try:
        with tqdm(total=len(pairs), unit="file") as bar:
            for local_file, repo_path in pairs:
                bar.set_description(Path(repo_path).name)
                last_exc: BaseException | None = None

                for attempt in range(1, _MAX_RETRIES + 1):
                    future = api.run_as_future(
                        api.upload_file,
                        path_or_fileobj=local_file,
                        path_in_repo=repo_path,
                        repo_id=repo_id,
                        repo_type=repo_type,
                    )
                    done, _ = concurrent.futures.wait([future], timeout=_UPLOAD_TIMEOUT_SECONDS)
                    if done:
                        exc = future.exception()
                        if exc is None:
                            break
                        last_exc = exc
                        tqdm.write(f"  attempt {attempt} failed: {exc!r}")
                    else:
                        future.cancel()
                        last_exc = TimeoutError(
                            f"Upload of {repo_path} timed out after {_UPLOAD_TIMEOUT_SECONDS}s"
                        )
                        tqdm.write(f"  attempt {attempt} timed out, retrying...")

                    api = hf_ensure_repo(repo_id, private=private, repo_type=repo_type)
                else:
                    raise RuntimeError(
                        f"Failed to upload {repo_path} after {_MAX_RETRIES} attempts"
                    ) from last_exc

                bar.update(1)
    finally:
        enable_progress_bars()
