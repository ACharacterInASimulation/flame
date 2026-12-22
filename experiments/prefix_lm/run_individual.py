"""Run one GPU worker for the static grid. All workers in a wave share the same claims directory."""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from experiments.prefix_lm import plan_individual as plan


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def tasks(rows):
    """Start the matched-cost anchors, then fill the pool with large models first."""
    anchors = [row for row in rows if row["stage"] in {"rate", "depth", "wide", "narrow", "anchors"}]
    largest = sorted(rows, key=lambda row: -row["forward_flops_per_token"])
    first, second = plan.costs.STUDY["budgets"][:2]
    for name, budget in (("2.5B", first), ("5B", second)):
        order = anchors + [r for r in largest if r not in anchors] if name == "2.5B" else largest
        for row in order:
            yield row, name, budget


def verify(directory, row, budget, reference):
    """Reject a mislabeled, partial or incompatible endpoint before reusing it."""
    trial = json.loads((directory / "trial.json").read_text())
    result = json.loads((directory / "result.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    expected = {
        "individual": True, "width": row["width"], "depth": row["depth"], "params": row["params"],
        "residual": row["residual"], "lr": row["peak_lr"], "seed": row["seed"], "steps": budget["steps"],
        "scale": 3 / row["depth"] if row["residual"] == "completep" else 1.0,
        "validation_subset": "full", "validation_targets": 33521664, "deterministic": True,
    }
    expected.update(reference["trial"])
    mismatch = [key for key, value in expected.items() if trial.get(key) != value]
    if mismatch:
        raise ValueError(f"{directory} mismatches {mismatch}")
    if (config["exit_widths"] != [row["width"]] or config["exit_depths"] != [row["depth"]]
            or config["membership_normalized_gradients"] or config["loss_type"] != "cross_entropy"
            or config["completep_base_depth"] != (3 if row["residual"] == "completep" else None)):
        raise ValueError(f"Wrong model configuration in {directory}")
    if (result["step"] != budget["steps"] or result["train_sha256"] != reference["train_sha256"]
            or not math.isfinite(result["validation_ce"])):
        raise ValueError(f"Invalid result in {directory}")
    fork = budget["fork_after_step"]
    for file in ("model.safetensors", "val_nll.npy", "val_ce.npy", "resume.pt", f"step-{fork}.pt"):
        if not (directory / file).stat().st_size:
            raise ValueError(f"Empty {directory / file}")


def command(data, run, row, name, budget):
    out = run / name
    cmd = [sys.executable, "-u", "-m", "experiments.prefix_lm.tune_depth", "--individual",
           "--data", str(data), "--output", str(out), "--width", str(row["width"]),
           "--depth", str(row["depth"]), "--lr", str(row["peak_lr"]), "--residual", row["residual"],
           "--seed", str(row["seed"]), "--steps", str(budget["steps"])]
    if (out / "resume.pt").is_file():
        cmd.append("--resume")
    elif name == "5B":
        cmd.extend(["--extend-from", str(run / "2.5B")])
    return cmd


def worker(args, rows, references):
    # O_EXCL on the shared filesystem elects one worker per endpoint. Claims survive a kill.
    # Use a fresh wave only after all previous steps have stopped.
    claims = args.root / "claims" / args.wave
    claims.mkdir(parents=True, exist_ok=True)
    worker_id = f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}.{os.environ['SLURM_PROCID']}"
    identity = f"worker={worker_id} host={socket.gethostname()} gpu={os.environ['CUDA_VISIBLE_DEVICES']}"
    for row, name, budget in tasks(rows):
        if time.time() >= args.stop_claiming:
            break
        run = args.root / row["run_id"]
        out = run / name
        if (out / "result.json").is_file() or run.is_symlink():
            continue
        if name == "5B" and not (run / "2.5B/result.json").is_file():
            continue
        claim = claims / f"{run.name}-{name}"
        try:
            f = claim.open("x")
        except FileExistsError:
            continue
        with f:
            f.write(f"{timestamp()} {identity}\n")
        if name == "5B":
            verify(run / "2.5B", row, plan.costs.STUDY["budgets"][0], references["2.5B"])
        run.mkdir(exist_ok=True)
        if out.exists() and not (out / "resume.pt").exists():
            # A step can expire before the first optimizer checkpoint. Preserve its files.
            out.rename(run / f"{name}.interrupted-{worker_id}")
        cmd = command(args.data, run, row, name, budget)
        event = f"{timestamp()} {identity} run={run.name} budget={name} resume={'--resume' in cmd}"
        print("start", event, flush=True)
        with (run / "start.txt").open("a") as log:
            print(event, file=log)
        with (run / f"{name}.log").open("a") as log:
            print(event, file=log, flush=True)
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify(out, row, budget, references[name])
        print(f"finished {timestamp()} {identity} run={run.name} budget={name}", flush=True)
    print(f"done {timestamp()} {identity}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--wave", required=True)
    parser.add_argument("--stop-claiming", type=int, required=True, help="Unix time to stop starting new endpoints")
    parser.add_argument("--check", action="store_true", help="Verify completed endpoints without starting training")
    args = parser.parse_args()
    references = json.loads((args.root / "reference.json").read_text())
    rows = list(plan.grid(references["residual"], references["lr"]))
    if (args.root / "runs.tsv").read_text() != plan.costs.tsv(rows):
        raise ValueError("Unexpected grid manifest")
    if (args.data / "dataset_manifest.json").read_bytes() != (args.root / "dataset_manifest.json").read_bytes():
        raise ValueError("Packed corpus has changed")
    if args.check:
        counts = {"2.5B": 0, "5B": 0}
        for row, name, budget in tasks(rows):
            run = args.root / row["run_id"]
            out = run / name
            if run.is_symlink() or (out / "result.json").exists():
                verify(out, row, budget, references[name])
                counts[name] += 1
        print(f"Verified {len(rows)} models, completed endpoints {counts}")
    else:
        worker(args, rows, references)


if __name__ == "__main__":
    main()
