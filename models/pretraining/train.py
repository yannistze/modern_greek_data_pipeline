"""
Pretrain BERT-base from scratch (masked words and next sentence), following GREEK-BERT.

Restartable: run the same command again and it continues from the newest checkpoint, at the same place in the
data. When --max-minutes is up it saves and writes <output-dir>/CONTINUE, so that the job script queues the next
job. When all passes are done it writes <output-dir>/model and <output-dir>/DONE.

<output-dir>/progress.log is the readable record of the whole run (all jobs), metrics.jsonl the same numbers for
plotting, run.json the settings, and usage.json counts the GPU-hours. pretraining.hub uploads them with the newest
checkpoint.

    torchrun --nproc_per_node 4 --module pretraining.train --data-dir DIR --tokenizer DIR --output-dir DIR
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy
import tokenizers
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from transformers import BertConfig, BertForPreTraining

from pretraining import data
from pretraining.index import load_index

PASSES = 2  # over the whole corpus
BATCH_SIZE = 256  # over all GPUs
LEARNING_RATE = 1e-4
WARMUP_STEPS = 10_000
SEED = 42
POOL_BYTES = 3_000_000_000  # 3 GB of text shuffled together
CHECKPOINT_MINUTES = 30
LOG_EVERY = 100  # steps between lines on the screen
REPORT_EVERY = 1_000  # steps between lines in progress.log
CREDITS_PER_GPU_HOUR = 133.42  # DeltaAI
# Model-only copies are kept at every tenth of the text; the finished model is the last one.
MILESTONES = 10
MODEL_EVERY = (
    1  # model/ is rewritten at every Nth checkpoint (1: each time, 0: only when a job ends)
)
EVAL_EVERY = 5_000
EVAL_BATCHES = 50
EVAL_BYTES = 60_000_000  # 60 MB of text; enough for EVAL_BATCHES
EVAL_SOURCE = "hellenic_parliament_plenary_sessions"  # not in the index, so never trained on
MODEL_OVERRIDES: dict = {}  # tests use a very small model


class Pretraining(torch.nn.Module):
    """BERT with both heads, scoring the vocabulary only at the masked positions to save memory."""

    def __init__(self, config):
        super().__init__()
        self.model = BertForPreTraining(config)

    def forward(
        self, input_ids, attention_mask, token_type_ids, mlm_positions, mlm_labels, next_sentence
    ):
        output = self.model.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        )
        hidden = output.last_hidden_state
        picked = hidden.gather(1, mlm_positions.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        mlm_logits = self.model.cls.predictions(picked)
        mlm = F.cross_entropy(
            mlm_logits.float().flatten(0, 1), mlm_labels.flatten()
        )  # -100 is ignored
        nsp_logits = self.model.cls.seq_relationship(output.pooler_output)
        nsp = F.cross_entropy(nsp_logits.float(), next_sentence)
        accuracy = (nsp_logits.argmax(-1) == next_sentence).float().mean()
        return mlm + nsp, torch.stack([mlm, nsp, accuracy]).detach()


def learning_rate(step: int, progress: float) -> float:
    """Linear warmup, then linear decay to zero at the end of the text (`progress` runs from 0 to 1)."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / WARMUP_STEPS
    return LEARNING_RATE * (1 - progress)


def save_checkpoint(
    folder: Path,
    accelerator,
    model,
    optimizer,
    position: dict,
    run: dict,
    info: dict,
    keep: int = 3,
):
    """
    Written under a temporary name first, so a checkpoint that exists is always complete. `info` goes beside it
    as step-N.json, written first, so a checkpoint is never without it.
    """
    state = {
        "model": accelerator.unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "position": position,
        "run": run,
    }
    path = folder / f"step-{position['step']:09d}.pt"
    if path.exists():  # never replaced: after a restart the same step can come round again
        return
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    for old in sorted(folder.glob("step-*.pt"))[:-keep]:
        old.unlink()
        old.with_suffix(".json").unlink(missing_ok=True)
    print(f"saved {path.name}", flush=True)


def upload_in_background(output_dir: Path, running):
    """Send what is new to the Hub without stopping the training; a failed upload only fails that attempt."""
    if (running is not None and running.poll() is None) or not os.environ.get("HF_BERT_REPO_ID"):
        return running  # one at a time; the next one also sends what this one did not get to
    return subprocess.Popen(
        [sys.executable, "-m", "pretraining.hub", "--output-dir", str(output_dir)]
    )


def to_device(batch: dict, device) -> dict:
    return {
        name: torch.from_numpy(values).to(device, non_blocking=True)
        for name, values in batch.items()
    }


@torch.no_grad()
def evaluate(model, batches: list, accelerator):
    model.eval()
    totals = sum(model(**to_device(batch, accelerator.device))[1] for batch in batches)
    model.train()
    return accelerator.reduce(totals / len(batches), reduction="mean").tolist()


def export(folder: Path, accelerator, model, tokenizer_dir: Path, info: dict):
    """
    Save the model and tokenizer in the usual Hugging Face layout, with `info` as training.json. The folder is
    written under a ".tmp" name and then moved into place, so one that exists is complete (the upload skips ".tmp").
    """
    temporary = folder.with_suffix(".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    accelerator.unwrap_model(model).model.save_pretrained(temporary)
    shutil.copytree(tokenizer_dir, temporary, dirs_exist_ok=True)
    # Without this, transformers 5 returns no sentence A/B ids for this tokenizer.
    path = temporary / "tokenizer_config.json"
    config = json.loads(path.read_text())
    config["model_input_names"] = ["input_ids", "token_type_ids", "attention_mask"]
    path.write_text(json.dumps(config, indent=2))
    (temporary / "training.json").write_text(json.dumps(info, indent=2))
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(temporary, folder)


def start_builder(target, *args):
    """Build a pool in a separate process, so that the GPUs do not wait for it."""
    process = multiprocessing.get_context("spawn").Process(target=target, args=args, daemon=True)
    process.start()
    return process


def finish_builder(process, folder: Path):
    process.join()
    if process.exitcode != 0 or not folder.exists():
        raise SystemExit(f"building {folder} failed; see the error above")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="folder holding the corpus files"
    )
    parser.add_argument("--index-dir", type=Path, help="default: <data-dir>/bert_pretrain_index")
    parser.add_argument("--tokenizer", type=Path, required=True, help="folder with tokenizer.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-minutes", type=float, default=float("inf"), help="save and stop after this long"
    )
    parser.add_argument(
        "--max-steps", type=int, help="pilot runs: stop at this step, without queueing more"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="over all GPUs; the recipe's is 256, other values are for measurements",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the model: same maths, for speed",
    )
    args = parser.parse_args()
    index_dir = args.index_dir or args.data_dir / "bert_pretrain_index"

    started = time.monotonic()
    cuda = torch.cuda.is_available()
    accelerator = Accelerator(mixed_precision="bf16" if cuda else "no")
    launched = int(os.environ.get("WORLD_SIZE", 1))
    if (
        launched != accelerator.num_processes
    ):  # else each process would train alone, on the same data
        raise SystemExit(
            f"{launched} processes were launched but only {accelerator.num_processes} work together "
            f"(is CUDA available? {cuda})"
        )
    set_seed(SEED)
    rank, world, main_process = (
        accelerator.process_index,
        accelerator.num_processes,
        accelerator.is_main_process,
    )
    batch_size = args.batch_size
    if batch_size % world:
        raise SystemExit(f"batch size {batch_size} does not divide over {world} GPUs")
    local = batch_size // world
    checkpoints = args.output_dir / "checkpoints"
    usage_file = args.output_dir / "usage.json"
    gpu_hours_before = (
        json.loads(usage_file.read_text())["gpu_hours"] if usage_file.exists() else 0.0
    )

    def gpu_hours() -> float:
        """GPU-hours of the whole run so far, which is what the allocation is charged."""
        return gpu_hours_before + (time.monotonic() - started) * world / 3600

    def note(message: str):
        """Print a line and add it to progress.log, which goes to the Hub with the checkpoints."""
        if main_process:
            line = f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC  {message}"
            print(line, flush=True)
            with (args.output_dir / "progress.log").open("a") as log:
                log.write(line + "\n")

    def save_usage():
        if main_process:
            usage_file.write_text(json.dumps({"gpu_hours": round(gpu_hours(), 3)}))

    def metric(**values):
        """One line of numbers in metrics.jsonl, for plotting."""
        if main_process:
            with (args.output_dir / "metrics.jsonl").open("a") as log:
                now = datetime.now(UTC).isoformat(timespec="seconds")
                log.write(json.dumps({"time": now, **values}) + "\n")

    def describe(kind: str, finished: bool = False) -> dict:
        """What a saved checkpoint, milestone or model is, written beside it so it can be read without loading it."""
        return {
            "kind": kind,
            "finished": finished,  # training is complete
            **position,
            "pass": min(int(position["progress"] * PASSES) + 1, PASSES),
            "gpu_hours": round(gpu_hours(), 2),
            "saved": datetime.now(UTC).isoformat(timespec="seconds"),
            "tokenizer": args.tokenizer.name,
            "run": run,
        }

    if main_process:
        checkpoints.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "CONTINUE").unlink(missing_ok=True)
    accelerator.wait_for_everyone()

    pieces = load_index(index_dir, args.data_dir)
    pools = data.plan_pools([piece.length for _, piece in pieces], PASSES, SEED, POOL_BYTES)
    sizes = [sum(pieces[i][1].length for i in pool) for pool in pools]
    tokenizer = data.load_tokenizer(args.tokenizer)

    config = BertConfig(
        vocab_size=tokenizer.get_vocab_size(),
        pad_token_id=tokenizer.token_to_id("[PAD]"),
        **MODEL_OVERRIDES,
    )
    model = Pretraining(config)
    # As in BERT: no weight decay for biases and layer norms.
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": 0.01},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=LEARNING_RATE,
        eps=1e-6,
        fused=cuda,
    )

    # Everything that changes the data order, the examples or the schedule; a resume must match it.
    run = dict(
        index=hashlib.sha256(
            json.dumps([(path.name, *piece) for path, piece in pieces]).encode()
        ).hexdigest()[:16],
        tokenizer=hashlib.sha256((args.tokenizer / "tokenizer.json").read_bytes()).hexdigest()[:16],
        passes=PASSES,
        batch_size=batch_size,
        seed=SEED,
        pool_bytes=POOL_BYTES,
        lr=LEARNING_RATE,
        warmup=WARMUP_STEPS,
        hidden=config.hidden_size,
        max_len=data.MAX_LEN,
        mask=data.MASK_PROB,
        short=data.SHORT_SEQ_PROB,
        numpy=numpy.__version__,
        tokenizers=tokenizers.__version__,
    )

    if main_process and not (args.output_dir / "run.json").exists():
        (args.output_dir / "run.json").write_text(
            json.dumps(
                {
                    "created": datetime.now(UTC).isoformat(timespec="seconds"),
                    "first_job": os.environ.get("SLURM_JOB_ID", "local"),
                    "settings": run,
                    "model": config.to_dict(),
                    "tokenizer_folder": args.tokenizer.name,
                    "evaluation": dict(source=EVAL_SOURCE, batches=EVAL_BATCHES, every=EVAL_EVERY),
                    "gpus": dict(
                        count=world, name=torch.cuda.get_device_name(0) if cuda else "cpu"
                    ),
                    "software": {
                        name: version(name) for name in ("torch", "transformers", "accelerate")
                    }
                    | {"cuda": torch.version.cuda},
                },
                indent=2,
            )
        )

    # Pools built with other settings must never be picked up, so their folder is named after the settings.
    pool_dir = args.output_dir / "pools" / hashlib.sha256(json.dumps(run).encode()).hexdigest()[:16]
    if main_process:
        pool_dir.mkdir(parents=True, exist_ok=True)

    # Where training is: the next batch to train on, and how much of the text came before it (0 to 1).
    position = {"step": 0, "pool": 0, "batch": 0, "progress": 0.0}
    state = None
    if found := sorted(checkpoints.glob("step-*.pt")):
        state = torch.load(found[-1], map_location="cpu", weights_only=True)
        if state["run"] != run:
            raise SystemExit(
                f"{found[-1]} belongs to a different run:\n{state['run']}\nnow:\n{run}"
            )
        model.load_state_dict(state["model"])
        position = state["position"]
    if args.compile:
        model.compile()  # in place: weight names stay, so checkpoints load either way
    model, optimizer = accelerator.prepare(model, optimizer)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        del state
    note(
        f"job {os.environ.get('SLURM_JOB_ID', 'local')} starts at step {position['step']:,}: "
        f"{len(pieces):,} pieces, {sum(sizes) / 1e9:,.0f} GB of text over {PASSES} passes in "
        f"{len(pools):,} pools; {gpu_hours_before:,.1f} GPU-hours used before"
    )
    note(
        f"attention: {config._attn_implementation}, torch.compile: {args.compile}, "
        f"batch {batch_size} ({local} per GPU on {world} GPUs)"
    )

    eval_dir = pool_dir / "eval"
    if main_process and not eval_dir.exists():
        paths = sorted(
            p
            for p in args.data_dir.glob("**/bert_pretrain/*.txt.zst")
            if p.relative_to(args.data_dir).parts[0] == EVAL_SOURCE
        )
        if paths:
            finish_builder(
                start_builder(
                    data.build_from_files, paths, EVAL_BYTES, args.tokenizer, [SEED], eval_dir
                ),
                eval_dir,
            )
    accelerator.wait_for_everyone()
    validation = []
    if eval_dir.exists():
        pool = data.load_pool(eval_dir)
        count = min(EVAL_BATCHES, len(pool[1]) // batch_size)
        validation = [
            data.make_batch(
                pool,
                range(n * batch_size + rank * local, n * batch_size + (rank + 1) * local),
                [SEED],
                tokenizer,
            )
            for n in range(count)
        ]
    note(f"{len(validation)} evaluation batches from {EVAL_SOURCE}")

    def build(number: int):
        """Main process: start building pool `number`, unless it is there."""
        folder = pool_dir / f"{number:05d}"
        if folder.exists():
            return None
        chosen = [pieces[i] for i in pools[number]]
        return start_builder(data.build_from_pieces, chosen, args.tokenizer, [SEED, number], folder)

    model.train()
    first_step = position["step"]
    stop = args.max_steps is not None and first_step >= args.max_steps
    sums, waited, logged, logged_step, saved = (
        0,
        0.0,
        time.monotonic(),
        position["step"],
        time.monotonic(),
    )
    logged_progress = None  # how much of the text was done when the last line was written
    builder, building = None, -1  # the process preparing a pool, and which one
    uploader = None  # the process sending checkpoints to the Hub
    saves = 0  # checkpoints written by this job
    while position["pool"] < len(pools) and not stop:
        number, folder, ready = (
            position["pool"],
            pool_dir / f"{position['pool']:05d}",
            time.monotonic(),
        )
        if main_process:
            if not folder.exists():
                finish_builder(builder if building == number and builder else build(number), folder)
            if number + 1 < len(pools):
                builder, building = build(number + 1), number + 1
        accelerator.wait_for_everyone()
        if main_process:  # everyone is past the older pools
            for old in pool_dir.glob("[0-9]*"):
                if old.suffix != ".tmp" and int(old.name) < number:
                    shutil.rmtree(old)
        pool = data.load_pool(folder)
        batches = (
            len(pool[1]) // batch_size
        )  # the last few examples of a pool, under one batch, are left out
        waited += time.monotonic() - ready

        while position["batch"] < batches and not stop:
            step, batch = position["step"], position["batch"]
            progress = (sum(sizes[:number]) + sizes[number] * batch / batches) / sum(sizes)
            if logged_progress is None:
                logged_progress = progress
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, progress)
            ready = time.monotonic()
            first = batch * batch_size + rank * local
            inputs = data.make_batch(pool, range(first, first + local), [SEED, number], tokenizer)
            waited += time.monotonic() - ready
            torch.manual_seed(SEED + step * world + rank)  # dropout
            loss, metrics = model(**to_device(inputs, accelerator.device))
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sums = sums + metrics
            step += 1
            after = (sum(sizes[:number]) + sizes[number] * (batch + 1) / batches) / sum(sizes)
            position = {"step": step, "pool": number, "batch": batch + 1, "progress": after}
            tenth = int(after * MILESTONES)
            folder = args.output_dir / "milestones" / f"text-{tenth * 100 // MILESTONES}pct"
            if (  # never replaced: after a restart the same tenth can be crossed again
                main_process
                and 0 < tenth < MILESTONES
                and tenth > int(progress * MILESTONES)
                and not folder.exists()
                and math.isfinite(loss.item())
            ):
                export(folder, accelerator, model, args.tokenizer, describe("milestone"))
                note(f"step {step:,} | milestone {folder.name} saved")
                metric(kind="milestone", name=folder.name, step=step, progress=round(after, 5))

            if step % LOG_EVERY == 0:
                count = step - logged_step
                mlm, nsp, accuracy = accelerator.reduce(sums / count, reduction="mean").tolist()
                if not math.isfinite(mlm + nsp):
                    raise SystemExit(
                        f"loss is not finite at step {step}; the last checkpoint is still good"
                    )
                seconds = time.monotonic() - logged
                gained = progress - logged_progress
                left = (
                    f"about {(1 - progress) * seconds / gained / 3600:,.1f} h left"
                    if gained > 0
                    else ""
                )
                used = gpu_hours()
                peak, total = (
                    (torch.cuda.max_memory_allocated() / 1e9, torch.cuda.mem_get_info()[1] / 1e9)
                    if cuda
                    else (0, 0)
                )
                speed, waiting = count * batch_size * data.MAX_LEN / seconds, waited / seconds
                line = (
                    f"step {step:,} | pass {min(int(progress * PASSES) + 1, PASSES)} of {PASSES}, "
                    f"{progress:.1%} of the text | mlm {mlm:.3f} nsp {nsp:.3f} (acc {accuracy:.1%}) "
                    f"| lr {optimizer.param_groups[0]['lr']:.1e} "
                    f"| {speed:,.0f} tok/s, waiting for data {waiting:.0%} "
                    f"| GPU memory peak {peak:.1f} of {total:.1f} GB "
                    f"| {used:,.1f} GPU-hours ({used * CREDITS_PER_GPU_HOUR:,.0f} credits) so far | {left}"
                )
                if step % REPORT_EVERY == 0:
                    note(line)
                    metric(
                        kind="train",
                        step=step,
                        progress=round(progress, 5),
                        mlm=round(mlm, 4),
                        nsp=round(nsp, 4),
                        nsp_accuracy=round(accuracy, 4),
                        lr=optimizer.param_groups[0]["lr"],
                        tokens_per_second=round(speed),
                        data_wait=round(waiting, 3),
                        gpu_memory_peak_gb=round(peak, 1),
                        gpu_hours=round(used, 2),
                    )
                else:
                    accelerator.print(line, flush=True)
                sums, waited, logged, logged_step, logged_progress = (
                    0,
                    0.0,
                    time.monotonic(),
                    step,
                    progress,
                )

            if validation and step % EVAL_EVERY == 0:
                mlm, nsp, accuracy = evaluate(model, validation, accelerator)
                note(
                    f"step {step:,} | evaluation on {EVAL_SOURCE}: mlm {mlm:.3f} "
                    f"(perplexity {math.exp(mlm):.1f}) nsp {nsp:.3f} (acc {accuracy:.1%})"
                )
                metric(
                    kind="evaluation",
                    step=step,
                    mlm=round(mlm, 4),
                    perplexity=round(math.exp(mlm), 2),
                    nsp=round(nsp, 4),
                    nsp_accuracy=round(accuracy, 4),
                )

            stop = step == args.max_steps
            # All GPUs must agree on stopping, so the clock of the main process decides for everyone.
            if step % 20 == 0:
                if main_process and time.monotonic() - started > args.max_minutes * 60:
                    accelerator.set_trigger()
                stop = accelerator.check_trigger() or stop
            if time.monotonic() - saved > CHECKPOINT_MINUTES * 60 and not stop:
                if main_process and math.isfinite(loss.item()):
                    save_checkpoint(
                        checkpoints,
                        accelerator,
                        model,
                        optimizer,
                        position,
                        run,
                        describe("checkpoint"),
                    )
                    saves += 1
                    if MODEL_EVERY and saves % MODEL_EVERY == 0:
                        export(
                            args.output_dir / "model",
                            accelerator,
                            model,
                            args.tokenizer,
                            describe("model"),
                        )
                    save_usage()
                    uploader = upload_in_background(args.output_dir, uploader)
                saved = time.monotonic()

        if position["batch"] >= batches:
            position = {
                "step": position["step"],
                "pool": number + 1,
                "batch": 0,
                "progress": sum(sizes[: number + 1]) / sum(sizes),
            }

    done = position["pool"] >= len(pools)
    accelerator.wait_for_everyone()
    if main_process:
        save_checkpoint(
            checkpoints, accelerator, model, optimizer, position, run, describe("checkpoint", done)
        )
        export(
            args.output_dir / "model", accelerator, model, args.tokenizer, describe("model", done)
        )
        save_usage()
        if uploader:
            uploader.wait()  # the job script sends the rest
        # Only a job that got somewhere queues the next one, so a broken setup cannot loop.
        queued = not done and position["step"] != args.max_steps and position["step"] > first_step
        if done:
            (args.output_dir / "DONE").write_text(f"{position['step']}\n")
        elif queued:
            (args.output_dir / "CONTINUE").write_text(f"{position['step']}\n")
        used = gpu_hours()
        ending = (
            "training is complete"
            if done
            else "the next job continues"
            if queued
            else "nothing is queued"
        )
        note(
            f"job ends at step {position['step']:,}: {ending}; {used - gpu_hours_before:,.1f} GPU-hours "
            f"this job, {used:,.1f} in all ({used * CREDITS_PER_GPU_HOUR:,.0f} credits)"
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
