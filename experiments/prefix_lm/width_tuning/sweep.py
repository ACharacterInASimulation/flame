"""Plan or run the one-seed E0 search at width 64. An invocation without --run only reads files."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

SEED = 45
STEPS = 9537
DECAYS = (0.01, math.sqrt(0.001), 0.1)

# The loader hashes int32 windows in consumption order. The manifest hashes the raw uint16 files.
REPO = Path(__file__).resolve().parents[3]
CORPUS = "fineweb_edu_50b_gpt2"
E0_MANIFEST = REPO / "configs/prefix_lm" / CORPUS / "dataset_manifest.json"
E0_VALIDATION = "f3f3b35bcf2fca0bfbed2cbb9acb1f01ae570f38e9c90ee92746ac1c3923b46f"
E0_TRAIN = "a88845a8d3c79d4a778907e3384987508ae627a2ced794d9bcc4618e02b1005e"


def check_data(directory):
    """Replay the complete E0 sample on CPU, including the same loader partitions as training."""
    if (directory / "dataset_manifest.json").read_bytes() != E0_MANIFEST.read_bytes():
        raise ValueError("Dataset manifest differs from the pinned E0 corpus")
    from experiments.prefix_lm import tune_depth as trainer

    val = trainer.validation_batches(directory / "val.bin", full=True)
    if hashlib.sha256(val.numpy()).hexdigest() != E0_VALIDATION:
        raise ValueError("Validation windows differ from E0")
    digest = ""
    for chunk in trainer.train_chunks(directory, SEED, STEPS):
        for host in chunk:
            digest = trainer.update_digest(digest, host)
    if digest != E0_TRAIN:
        raise ValueError("Training tokens or sampling order differ from E0")
    print(f"Verified E0 validation windows and {STEPS} updates at seed {SEED}. train_sha256={digest}", flush=True)


@dataclass(frozen=True, order=True)
class Trial:
    lr: float
    wd: float
    std: float


@dataclass(frozen=True)
class Job:
    depth: int
    trial: Trial
    path: Path


def stage_a(depth, reference=None):
    if depth == 6:
        lr, std = 0.001, 0.02
    else:
        if reference is None:
            raise ValueError("Finish the width-64 depth-6 sweep first")
        lr, std = reference.lr * math.sqrt(6 / depth), reference.std
    return [Trial(lr * 2**j, wd, std) for j in range(-3, 4) for wd in DECAYS]


def winner(scores):
    if not scores:
        raise ValueError("No eligible validation scores. Review the failed trials")
    return min(scores, key=lambda t: (scores[t], t))


def stage_b(scores):
    """Reuse the center std from A and choose up to three neighboring stable rates."""
    best = winner(scores)
    rates = [t.lr for t in scores if t.wd == best.wd]
    nearest = sorted(rates, key=lambda lr: (abs(math.log2(lr / best.lr)), lr))[:3]
    return [Trial(lr, best.wd, best.std * 2 ** (k / 2)) for lr in sorted(nearest) for k in (-2, -1, 1, 2)]


def stage_c(scores, center_std):
    best = winner(scores)
    if best.std == center_std:
        return []
    return [replace(best, wd=wd) for wd in DECAYS if wd != best.wd]


def command(depth, t, data, path):
    cmd = [
        sys.executable, "-u", "-m", "experiments.prefix_lm.tune_depth", "--individual", "--e0",
        "--width", "1", "--depth", str(depth), "--residual", "add", "--attention-backend", "flash_attn",
        "--cuda-graph", "--seed", str(SEED), "--steps", str(STEPS), "--lr", str(t.lr),
        "--row-init-std", str(t.std), "--weight-decay", str(t.wd), "--data", str(data), "--output", str(path),
    ]
    if (path / "resume.pt").is_file():
        cmd.append("--resume")
    elif path.exists():
        raise ValueError(f"{path} exists without a resumable checkpoint. Inspect its log before retrying")
    return cmd


def score(path, t, depth, data, fingerprints):
    """Only pool comparable endpoints. A failed job cannot silently disappear from a stage."""
    meta = json.loads((path / "trial.json").read_text())
    result = json.loads((path / "result.json").read_text())
    expected = dict(width=1, depth=depth, seed=SEED, e0=True, individual=True, steps=STEPS,
                    lr=t.lr, row_init_std=t.std, residual="add", scale=1.0,
                    init_reference_depth=6, embedding_std=0.02, mu_elastic_hidden=True, position_embedding_type="rope",
                    rope_theta=10000.0, cuda_graph=True, attention_backend="flash_attn",
                    bf16_reduced_precision_reduction=False, deterministic=True, validation_targets=33521664,
                    validation_subset="full", input_tokens=STEPS * 262144)
    if data is None:
        # An external reference has its own mount point. Require the exact E0 stream instead.
        expected.update(manifest_sha256=hashlib.sha256(E0_MANIFEST.read_bytes()).hexdigest(), val_sha256=E0_VALIDATION)
        if result.get("train_sha256") != E0_TRAIN:
            raise ValueError(f"Different training tokens or sampling order in {path}")
    else:
        expected["data"] = str(data)
    if any(meta.get(k) != v for k, v in expected.items()) or meta["optimizer"]["weight_decay"] != t.wd:
        raise ValueError(f"Incompatible trial in {path}. Use a fresh --root if the search changed")
    ce = result["validation_ce"]
    if result["step"] != STEPS or not math.isfinite(ce) or not result["train_sha256"]:
        raise ValueError(f"Invalid endpoint in {path}")
    runtime = (meta["flash_attn_version"], meta["torch"])
    if runtime != fingerprints.setdefault("runtime", runtime):
        raise ValueError(f"Different FlashAttention or PyTorch version in {path}")
    shared = (meta["manifest_sha256"], meta["val_sha256"], result["train_sha256"], meta["schedule"],
              meta["optimizer"]["beta1"], meta["optimizer"]["beta2"], meta["optimizer"]["eps"],
              meta["max_norm"])
    if shared != fingerprints.setdefault("recipe", shared):
        raise ValueError(f"Different dataset, schedule, optimizer or token order in {path}")
    key = (depth, t.std)
    if meta["init_sha256"] != fingerprints.setdefault(key, meta["init_sha256"]):
        raise ValueError(f"Unmatched initialization at fixed depth and std in {path}")
    return ce


def sweep(args, depth, fingerprints, reference=None, *, queue=None):
    """Visit eligible stages. A pool collects pending jobs instead of running them inline."""
    directory = args.root / f"w64_d{depth}"
    anchor = depth != args.depth
    initial = stage_a(depth, reference)
    scores = {}
    excluded = {}
    for stage in "ABC":
        if stage == "A":
            trials = initial
        elif stage == "B":
            trials = stage_b(scores)
            if winner(scores).lr in (initial[0].lr, initial[-1].lr):
                print("Warning: A selected a boundary LR. B stays within the tested grid.")
        else:
            trials = stage_c(scores, initial[0].std)
        selected = not anchor and args.stage in ("all", stage)
        if selected and queue is None:
            print(f"Width 64, depth {depth}, stage {stage}, {len(trials)} new candidates, seed {SEED}")
            if args.index is not None and not 1 <= args.index <= len(trials):
                raise ValueError(f"Choose a one-based index from 1 through {len(trials)}")
        pending = []
        for i, trial in enumerate(trials, 1):
            path = directory / f"{stage}{i:02d}"
            active = selected and args.index in (None, i)
            if active and queue is None:
                print(f"{path.name}  lr={trial.lr:.10g}  wd={trial.wd:.10g}  std={trial.std:.10g}", flush=True)
            reason = path / "exclude.txt"
            if reason.exists() and reason.read_text().strip():
                excluded[path.name] = reason.read_text().strip()
                print(f"Excluded {path.name}  {excluded[path.name]}")
                continue
            result = path / "result.json"
            if not result.exists() and active and queue is not None:
                queue.append(Job(depth, trial, path))
            elif not result.exists() and active and args.run:
                directory.mkdir(parents=True, exist_ok=True)
                cmd = command(depth, trial, args.data, path)
                log = path.with_suffix(".log")
                print(f"Training log at {log}", flush=True)
                with log.open("a") as stream:
                    subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
            if not result.exists():
                pending.append(path.name)
            else:
                scores[trial] = score(path, trial, depth, args.data, fingerprints)
        if pending:
            if queue is None:
                print(f"Depth {depth} stage {stage} pending  {', '.join(pending)}")
            if args.run and not selected:
                raise ValueError(f"Complete depth {depth} stage {stage} first")
            return None
        best = winner(scores)
        if selected:
            print(f"Best through {stage}  {best}  validation CE={scores[best]:.8f}")
        if not anchor and args.stage == stage and stage != "C":
            return best
    if not anchor and args.run:
        summary = dict(depth=depth, width=64, seed=SEED, best=asdict(best), validation_ce=scores[best],
                       excluded=excluded, eligible=len(scores))
        (directory / "best.json").write_text(json.dumps(summary, indent=2) + "\n")
    return best


def parse_options(parser):
    parser.add_argument("--stage", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--run", action="store_true", help="Execute missing trials and resume paused ones")
    local = REPO / "datasets" / CORPUS
    shared = REPO.parent / "yoco-flame/datasets" / CORPUS
    default_data = shared if not (local / "dataset_manifest.json").exists() and shared.is_dir() else local
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--root", type=Path, default=Path("exp/prefix_lm/e0_rope"))
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.root = args.root.resolve()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCHINDUCTOR_COMPILE_THREADS"):
        os.environ.setdefault(key, "2")
    return args


@contextmanager
def run_lock(root, *, pool=False):
    """An exclusive pool or a set of independent array indices can own this output root."""
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pool.lock").open("a") as lock:
        mode = fcntl.LOCK_EX if pool else fcntl.LOCK_SH
        try:
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another launcher is using {root}") from exc
        yield lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, required=True, choices=(3, 6, 9, 12))
    parser.add_argument("--index", type=int, help="Run one numbered candidate of a named stage on this GPU")
    args = parse_options(parser)
    if args.index is not None and args.stage == "all":
        parser.error("--index needs --stage A, B or C")
    fingerprints = {}
    try:
        with run_lock(args.root) if args.run else nullcontext():
            reference = None
            if args.depth != 6:
                reference = sweep(args, 6, fingerprints)
                if reference is None:
                    print(f"Depth {args.depth} waits for depth 6. Its LR center uses sqrt(6/{args.depth}) times the winner.")
                    return
            sweep(args, args.depth, fingerprints, reference)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
