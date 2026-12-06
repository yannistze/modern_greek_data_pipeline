#!/bin/bash
# DeltaAI, one node with 4 GPUs (4 SUs an hour). Submit from the models/ folder:  sbatch pretraining/job.sbatch
# Extra arguments go to pretraining.train and are kept by the next jobs.
# A measurement: RUN=pilot-1 sbatch --time=00:45:00 pretraining/job.sbatch --max-steps 1000 [--batch-size N] [--nodes=2 on sbatch]
# runs in its own folder $BASE/runs/pilot-1 and is not sent to the Hub.
#
# Each job runs 8 hours, stops itself 10 minutes before the limit, queues the next one and uploads what is new to
# the Hub (every checkpoint is sent as it is written, and the work folder keeps only the newest three). The next job
# starts only after this one has ended, at the same place in the data.
# Why 8 hours: ghx4 allows 48, but shorter jobs backfill sooner, and a checkpoint every 30 minutes means a node
# failure costs at most that (DeltaAI refunds nothing for hardware failures). Every job also spends some minutes
# starting up, so 2-hour jobs would waste more. Change it here, or with `sbatch --time=HH:MM:SS`.
# --requeue restarts a job after a node failure. A job that crashes queues nothing, so it cannot burn credits in a
# loop: fix it and submit again.
#
# Setup, once, with BASE as set below (`quota` shows the work directory; the corpus needs about 550 GB of it):
#   1. The venv, on a login node. The module brings PyTorch built for this ARM machine; the venv adds the rest.
#        module load python/miniforge3_pytorch/2.10.0 && conda activate base
#        python -m venv --system-site-packages $BASE/venv && source $BASE/venv/bin/activate
#        pip install uv && uv pip install -r pyproject.toml --extra pretrain      # from models/
#      NOT TRIED ON DELTAAI YET.
#   2. $BASE/hf.env, readable by you only (chmod 600), with the names of the Hub repos and your token:
#        export HF_TOKEN=...  HF_CORPUS_REPO_ID=...  HF_BERT_REPO_ID=...
#        export HF_HOME=$BASE/hf  HF_XET_HIGH_PERFORMANCE=1
#   3. The downloads: `sbatch pretraining/prepare.sbatch` (or run its last line on a login node, if that reaches
#      the Hub; the docs do not say whether compute nodes do).
#
#SBATCH --job-name=greek-bert
#SBATCH --account=CHANGE_ME-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1  # one launcher per node; it starts the 4 GPU processes
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288  # all of them: the whole node is charged anyway
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=%x-%j.out
#SBATCH --open-mode=append
#SBATCH --mail-type=FAIL

set -eo pipefail
BASE=/work/nvme/CHANGE_ME/$USER/greek-bert
TOKENIZER=wordpiece-75k  # or wordpiece-50k; each has its own run folder
OUT=$BASE/runs/${RUN:-bert-base-$TOKENIZER}  # RUN=pilot-1 sbatch ... keeps a measurement apart from the real run

module load python/miniforge3_pytorch/2.10.0  # DeltaAI's default: PyTorch 2.10.0, CUDA 12.9, as the nccl-ofi-plugin; the venv is built on it; no `conda activate` here
source "$BASE/venv/bin/activate"
source "$BASE/hf.env"
if [ -n "${RUN:-}" ]; then HF_BERT_REPO_ID=""; fi  # a measurement stays here: nothing is sent to the Hub
cd "$SLURM_SUBMIT_DIR"
if [ -f "$OUT/DONE" ]; then echo "training is already complete"; exit 0; fi

# Stop 10 minutes before whatever --time this job really got.
MAX_MINUTES=$(( (${SLURM_JOB_END_TIME:?} - $(date +%s)) / 60 - 10 ))
if [ "$MAX_MINUTES" -le 0 ]; then echo "ask for more than 10 minutes"; exit 1; fi

# The way DeltaAI's multi-node example finds the head node. No NCCL variables are set: the docs say the module does it.
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD" hostname -I | awk '{print $1}')
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" python -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" --nproc_per_node=4 --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d \
    --rdzv_endpoint="$HEAD_IP:29500" \
    --module pretraining.train \
    --data-dir "$BASE/corpus/data" --index-dir "$BASE/corpus/bert_pretrain_index" \
    --tokenizer "$BASE/tokenizers/$TOKENIZER" --output-dir "$OUT" --max-minutes "$MAX_MINUTES" "$@"

# Queue the next job first. It waits for this one to end, wherever this one ends, so it never meets a half-uploaded
# checkpoint, and its wait in the queue has already passed by then.
if [ -f "$OUT/CONTINUE" ]; then
    sbatch --nodes="$SLURM_NNODES" --dependency=afterany:"$SLURM_JOB_ID" pretraining/job.sbatch "$@"
fi
# Training must not fail because the Hub could not be reached: the checkpoint stays in $OUT.
if [ -n "${HF_BERT_REPO_ID:-}" ]; then
    python -m pretraining.hub --output-dir "$OUT" --squash || echo "upload to the Hub failed; the checkpoints are in $OUT"
fi
