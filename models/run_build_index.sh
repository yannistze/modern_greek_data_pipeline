#!/usr/bin/env bash
# Builds the BERT pretraining corpus index via uv (see pretraining/build_index.py).
#
# HF_CORPUS_REPO_ID and HF_TOKEN are taken from MDRN_GR_APP_HF_CORPUS_REPO_ID and MDRN_GR_APP_HF_TOKEN
# in the repo's .env (the mapping of the notebooks' docker-compose.yaml), unless already set in the shell.
#
# Usage:
#   ./run_build_index.sh --data-dir /path/to/corpus [--output-dir /path/to/index] [--upload]
#
# The corpus is read from --data-dir and left as it is. The index goes to --output-dir
# (default: <data-dir>/bert_pretrain_index/); --upload also puts it in the corpus repo and squashes that repo's history.
# Run again after an interruption to continue.

set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

cd "$(dirname "${BASH_SOURCE[0]}")"

# The value of one KEY=value line of the repo's .env. The file is read, not sourced.
env_file_value() {
    if [ -f ../.env ]; then sed -n "s/^$1=//p" ../.env | tail -1 | tr -d "\"' \r"; fi
}
export HF_CORPUS_REPO_ID="${HF_CORPUS_REPO_ID:-$(env_file_value MDRN_GR_APP_HF_CORPUS_REPO_ID)}"
export HF_TOKEN="${HF_TOKEN:-$(env_file_value MDRN_GR_APP_HF_TOKEN)}"
export HF_XET_HIGH_PERFORMANCE=1  # as in the upload notebooks

uv sync

LOG_DIR="log"
mkdir -p "$LOG_DIR"

RUN_LOG="$LOG_DIR/build_index_$(date '+%Y%m%d_%H%M%S').log"
uv run python -m pretraining.build_index "$@" 2>&1 | tee "$RUN_LOG"
