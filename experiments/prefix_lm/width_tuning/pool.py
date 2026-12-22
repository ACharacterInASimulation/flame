"""Dispatch independent E0 trials to the GPUs visible to one Slurm task on one node."""
import argparse
import json
import os
import signal
import subprocess
import time
from collections import deque
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from . import sweep as plan


def devices(limit, run):
    """Keep the allocation's original CUDA IDs when narrowing visibility for each child."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None or run:
        import torch

        count = torch.cuda.device_count()
    if mask is None:
        ids = [str(i) for i in range(count)]
    elif mask.strip() in ("", "-1"):
        ids = []
    else:
        ids = [item.strip() for item in mask.split(",")]
        if len(set(ids)) != len(ids) or any(not item or item == "-1" for item in ids):
            raise ValueError("Invalid or duplicate GPU IDs in CUDA_VISIBLE_DEVICES")
        if run and len(ids) != count:
            raise ValueError(f"CUDA sees {count} devices but CUDA_VISIBLE_DEVICES lists {len(ids)}")
    if limit is not None and limit < 1:
        raise ValueError("--gpus must be positive")
    if run and not ids:
        raise ValueError("No GPUs visible to this job")
    return ids[:limit]


def event(args, job, gpu, status, **details):
    record = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                  slurm_job=os.environ.get("SLURM_JOB_ID"), gpu=gpu, trial=str(job.path.relative_to(args.root)),
                  status=status, **details)
    line = json.dumps(record)
    with (args.root / "pool.jsonl").open("a") as stream:
        print(line, file=stream)
    print(line, flush=True)


def start(args, job, gpu, lock):
    job.path.parent.mkdir(parents=True, exist_ok=True)
    cmd = plan.command(job.depth, job.trial, args.data, job.path)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    with job.path.with_suffix(".log").open("a") as log:
        # Keep the exclusive lock alive if the parent dies before its children.
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))


def dispatch(args, depths, gpus, fingerprints, lock, reference=None):
    """Each depth advances independently once every candidate in its current stage succeeds."""
    ready = deque()
    remaining = {}
    running = {}
    failed = []

    def refresh(depth):
        jobs = []
        opts = argparse.Namespace(**vars(args), depth=depth, index=None)
        plan.sweep(opts, depth, fingerprints, reference, queue=jobs)
        if jobs:
            remaining[depth] = len(jobs)
            ready.extend(jobs)
            print(f"Depth {depth} stage {jobs[0].path.name[0]} has {len(jobs)} pending trials", flush=True)

    for depth in sorted(set(depths), reverse=True):
        refresh(depth)
    if not args.run:
        for job in ready:
            action = "resume" if (job.path / "resume.pt").is_file() else "start"
            print(f"{action} {job.path.relative_to(args.root)}  {job.trial}")
        return

    def failure(job, gpu, reason):
        # Leave this depth's remaining count nonzero. Never select past a failed candidate.
        failed.append(job.path.name if len(depths) == 1 else str(job.path.relative_to(args.root)))
        event(args, job, gpu, "failed", reason=reason)

    try:
        while ready or running:
            for gpu in gpus:
                if gpu in running or not ready:
                    continue
                job = ready.popleft()
                try:
                    worker = start(args, job, gpu, lock)
                except (OSError, ValueError) as exc:
                    failure(job, gpu, str(exc))
                    continue
                running[gpu] = job, worker
                event(args, job, gpu, "started", pid=worker.pid, resume="--resume" in worker.args)

            completed = [gpu for gpu, (_, worker) in running.items() if worker.poll() is not None]
            if not completed and running:
                time.sleep(1)
            for gpu in completed:
                job, worker = running.pop(gpu)
                if worker.returncode:
                    failure(job, gpu, f"exit {worker.returncode}, see {job.path.with_suffix('.log')}")
                    continue
                try:
                    ce = plan.score(job.path, job.trial, job.depth, args.data, fingerprints)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    failure(job, gpu, f"Invalid endpoint: {exc}")
                    continue
                event(args, job, gpu, "finished", validation_ce=ce)
                remaining[job.depth] -= 1
                if not remaining[job.depth]:
                    refresh(job.depth)
    finally:
        for _, worker in running.values():
            if worker.poll() is None:
                worker.terminate()
        for gpu, (job, worker) in running.items():
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            event(args, job, gpu, "interrupted", returncode=worker.returncode)
    if failed:
        raise ValueError(f"Review pool.jsonl and logs for {', '.join(failed)}. Rerun to resume eligible trials")


def launch(args):
    source = args.reference_root
    if source is not None:
        source = source.resolve()
        if 6 in args.depths or source == args.root.resolve():
            raise ValueError("Use --reference-root with a separate output root and depths 3, 9 or 12")
        if not (source / "w64_d6").is_dir():
            raise ValueError("Expected a w64_d6 directory under --reference-root")
    gpus = devices(args.gpus, args.run)
    print(f"{'Run' if args.run else 'Preview'} with {len(gpus)} GPU workers {gpus}", flush=True)
    if args.run and not (args.data / "dataset_manifest.json").is_file():
        raise ValueError(f"Missing dataset manifest in {args.data}")
    fingerprints = {}
    with plan.run_lock(args.root, pool=True) if args.run else nullcontext() as lock:
        if 6 in args.depths:
            dispatch(args, [6], gpus, fingerprints, lock)
        others = [d for d in args.depths if d != 6]
        if others:
            # Require the complete A/B/C selection, even if this invocation only requested stage A.
            anchor = argparse.Namespace(**(vars(args) | dict(depth=others[0], index=None, run=False)))
            if source is not None:
                anchor.root = source
                anchor.data = None
            reference = plan.sweep(anchor, 6, fingerprints)
            if reference is None:
                if args.run and 6 not in args.depths:
                    raise ValueError("Complete depth 6 first")
                print(f"Depths {others} wait for depth 6 to finish stages A, B and C")
                return
            if source is not None and args.run:
                import flash_attn
                import torch

                if (flash_attn.__version__, torch.__version__) != fingerprints["runtime"]:
                    raise ValueError("Match the FlashAttention and PyTorch versions of the six-layer reference")
                plan.check_data(args.data)
            dispatch(args, others, gpus, fingerprints, lock, reference)


def stop(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", "--depth", nargs="+", type=int, choices=(3, 6, 9, 12), default=[6],
                        help="Depths sharing this pool. Depth 6 runs first if requested")
    parser.add_argument("--gpus", type=int, help="Cap the number of workers. Default uses all visible GPUs")
    parser.add_argument("--reference-root", type=Path, help="Read a completed w64_d6 sweep from a separate results root")
    parser.add_argument("--check-data", action="store_true", help="Verify the E0 token stream on CPU and exit")
    args = plan.parse_options(parser)
    if args.check_data and args.run:
        parser.error("--check-data runs separately from training")
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.check_data:
            plan.check_data(args.data)
            return
        launch(args)
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Run the same command to resume saved checkpoints.\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
