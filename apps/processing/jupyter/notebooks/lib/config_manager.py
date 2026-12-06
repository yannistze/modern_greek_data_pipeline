import json
from datetime import date
from pathlib import Path

from lib.display import section

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parents[1] / "config.json"
COMPACT_CONFIG_PATH = Path(__file__).parents[1] / "config_compact.json"
HF_UPLOAD_CONFIG_PATH = Path(__file__).parents[1] / "config_hf_bert_pretrain.json"
HF_UPLOAD_FILES_CONFIG_PATH = Path(__file__).parents[1] / "config_hf_upload_files.json"

MATERIALIZED_DIR_NAME = "materialized"
DOCUMENTS_DIR_NAME = "documents"
CHECKPOINT_DIR_NAME = "checkpoints"


class RunStatus:
    PENDING = "pending"
    QUEUED = "queued"
    DONE = "done"


# ---------------------------------------------------------------------------
# Pipeline config
# ---------------------------------------------------------------------------


def load_run(data_location: Path | str) -> dict:
    """
    Find the single queued spider in config.json and resolve its output paths.

    Raises
    ------
    RuntimeError
        If there are no queued runs, or more than one.
    """
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    queued = [
        (spider, entry) for spider, entry in data.items() if entry.get("status") == RunStatus.QUEUED
    ]

    if not queued:
        raise RuntimeError("No queued run found in config.json. Set a spider's status to 'queued'.")
    if len(queued) > 1:
        found = ", ".join(s for s, _ in queued)
        raise RuntimeError(
            f"Multiple queued runs found in config.json: {found}. Only one may be queued at a time."
        )

    spider, entry = queued[0]
    run_date = date.today().strftime("%Y_%m_%d")
    materialized_dir = Path(data_location) / spider / MATERIALIZED_DIR_NAME / run_date

    checkpoint_dir = materialized_dir / CHECKPOINT_DIR_NAME
    return {
        "spider": spider,
        "documents_dir": materialized_dir / DOCUMENTS_DIR_NAME,
        "checkpoint_converted_dir": checkpoint_dir / "converted",
        "checkpoint_sanitized_dir": checkpoint_dir / "sanitized",
        "checkpoint_text_units_dir": checkpoint_dir / "text_units",
        "checkpoint_filtered_dir": checkpoint_dir / "filtered",
        "checkpoint_text_units_filtered_dir": checkpoint_dir / "text_units_filtered",
        "normalized_dir": materialized_dir / "normalized",
        "bert_pretrain_dir": materialized_dir / "bert_pretrain",
        "plots_dir": materialized_dir / "plots",
    }


def queue_next() -> None:
    """
    Promote the first ``pending`` entry in config.json to ``queued``.

    Raises
    ------
    RuntimeError
        If a run is already queued (only one queued entry is allowed at a time).
    """
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    already_queued = [s for s, e in data.items() if e.get("status") == RunStatus.QUEUED]
    if already_queued:
        raise RuntimeError(
            f"Cannot queue next — '{already_queued[0]}' is already queued. Mark it done first."
        )

    pending = [(s, e) for s, e in data.items() if e.get("status") == RunStatus.PENDING]
    if not pending:
        section("Queue Next", {"status": "no pending runs found"})
        return

    spider, _ = pending[0]
    data[spider]["status"] = RunStatus.QUEUED
    CONFIG_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    section("Queue Next", {"spider": spider, "status": RunStatus.QUEUED})


def mark_done(cfg: dict, run_id: str) -> None:
    """Flip the run status to ``done`` in config.json."""
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data[cfg["spider"]]["status"] = RunStatus.DONE
    CONFIG_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    section("Run Complete", {"spider": cfg["spider"], "run_id": run_id})


# ---------------------------------------------------------------------------
# Shared helpers (HF upload sections)
# ---------------------------------------------------------------------------


def _find_queued(path: Path) -> tuple[str, dict]:
    """Return the single queued ``(key, entry)`` pair from a config file, or raise."""
    data = json.loads(path.read_text(encoding="utf-8"))
    queued = [(k, v) for k, v in data.items() if v.get("status") == RunStatus.QUEUED]
    if not queued:
        raise RuntimeError(
            f"No queued entry found in {path.name}. Set an entry's status to 'queued'."
        )
    if len(queued) > 1:
        found = ", ".join(k for k, _ in queued)
        raise RuntimeError(
            f"Multiple queued entries found in {path.name}: {found}. "
            "Only one may be queued at a time."
        )
    return queued[0]


def mark_run_done(cfg: dict, config_path: Path, label: str) -> None:
    """Flip ``cfg["key"]`` status to ``done`` and print a section header."""
    key = cfg.get("spider") or cfg.get("name")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    data[key]["status"] = RunStatus.DONE
    config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    section(label, {k: v for k, v in cfg.items() if not isinstance(v, Path)})


# ---------------------------------------------------------------------------
# HF upload files config
# ---------------------------------------------------------------------------


def load_hf_upload_files_run() -> dict:
    name, entry = _find_queued(HF_UPLOAD_FILES_CONFIG_PATH)

    uploads = entry.get("uploads", [])
    if not uploads:
        raise RuntimeError(
            f"'uploads' list is empty for '{name}' in {HF_UPLOAD_FILES_CONFIG_PATH.name}."
        )

    return {"name": name, "uploads": uploads}
