#!/usr/bin/env bash
# Sets up and runs the full vocab-training matrix on a fresh Ubuntu VM via uv.
#
# Usage (after uploading the whole models/ folder to the VM):
#   ./run_tokenizer_matrix.sh --output-dir /path/to/output
#
# Downloads the stratified corpus and held-out eval corpus from HF_REPO_ID
# (auth via HF_TOKEN) into models/data/ — re-running is cheap, download_corpus
# skips files already present/unchanged locally. After training, evaluates
# every run's fragmentation (tokens per word/char) against the held-out text
# and writes evaluation.json to --output-dir.
#
# Logs `free -h` every 5s to memory_usage.log for the duration of the run —
# the unigram engine's suffix-array trainer holds ~16-18 bytes/char of
# structural overhead on top of the raw sampled text, so a run that OOMs
# shows up here as a steadily climbing/maxed-out "used" column rather than
# a bare crash with no diagnostic trail.

set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

cd "$(dirname "${BASH_SOURCE[0]}")"

uv sync

LOG_DIR="log"
mkdir -p "$LOG_DIR"

MEMORY_LOG="$LOG_DIR/memory_usage.log"
: > "$MEMORY_LOG"
(
    while true; do
        echo "[$(date '+%Y-%m-%d %H:%M:%S')]" >> "$MEMORY_LOG"
        free -h >> "$MEMORY_LOG"
        echo >> "$MEMORY_LOG"
        sleep 5
    done
) &
MEMORY_LOG_PID=$!
trap 'kill "$MEMORY_LOG_PID" 2>/dev/null' EXIT

# Saves stdout/stderr (tqdm bars included) to a timestamped log file, in
# addition to printing live to the terminal.
RUN_LOG="$LOG_DIR/run_matrix_$(date '+%Y%m%d_%H%M%S').log"
uv run python -m tokenizer.run_tokenizer_matrix "$@" 2>&1 | tee "$RUN_LOG"
