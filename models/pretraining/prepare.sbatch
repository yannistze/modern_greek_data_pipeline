#!/bin/bash
# DeltaAI. Downloads what the training jobs need from the Hub into $BASE: the corpus files and index (about 550 GB),
# the two tokenizers and, if an earlier run is on the Hub, its newest checkpoint. Submit from the models/ folder:
#   sbatch pretraining/prepare.sbatch
# Run it again if it stops early: files already complete are skipped. It uses a quarter of a node, so it is
# charged 1 SU an hour (at most 8 SUs, about 1,070 credits, for the 8 hours). If a login node reaches the Hub, the
# last line can be run there instead, for free. If nothing on DeltaAI reaches the Hub, copy $BASE/corpus,
# $BASE/tokenizers (and $BASE/runs) over with Globus, which the docs recommend for large transfers.
# The setup is described in job.sbatch.
#
#SBATCH --job-name=greek-bert-prepare
#SBATCH --account=CHANGE_ME-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=FAIL

set -eo pipefail
BASE=/work/nvme/CHANGE_ME/$USER/greek-bert

module load python/miniforge3_pytorch/2.10.0
source "$BASE/venv/bin/activate"
source "$BASE/hf.env"
cd "$SLURM_SUBMIT_DIR"

python -m pretraining.prepare --base-dir "$BASE"
