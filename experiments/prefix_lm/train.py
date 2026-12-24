"""Train or resume one independent pre-LN Prefix-LM. Width is in channels."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from custom_models.prefix_lm.attention import resolve_backend
from custom_models.prefix_lm.layers import TriangularLinear
from flame.packed import PackedRows, PackedSource

from . import grid
from .grid import STUDY

LENGTH = 1024
# This layout defines the packed token stream. Only regroup windows after sampling.
MICRO = 4
REPLICAS = 4
ACCUM = 16
WINDOWS_PER_UPDATE = REPLICAS * ACCUM * MICRO
INPUTS = WINDOWS_PER_UPDATE * LENGTH
VAL_ROWS = 32768
CHUNK_STEPS = 64


def microbatches(update, size):
    """Regroup one complete optimizer update without copying or changing token order."""
    return update.view(-1, size, LENGTH)


def trial_config(blocks, depth, *, attention_backend="auto", row_init_std=grid.MODEL["row_init_std"]):
    """Materialize the active prefix with a single tied output head."""
    block = grid.MODEL["width_block_size"]
    options = dict(
        grid.MODEL, hidden_size=block * blocks, intermediate_size=grid.MODEL["ffn_block_size"] * blocks,
        num_attention_heads=blocks, num_key_value_heads=blocks, num_hidden_layers=depth,
        exit_widths=[blocks], exit_depths=[depth], attention_backend=attention_backend, row_init_std=row_init_std,
    )
    return AutoConfig.for_model(**options)


def build_optimizer(model, lr, opt, *, fused=True):
    """Apply hidden-row LR and decay at the AdamW update, after global clipping."""
    kwargs = dict(lr=lr, betas=(opt["beta1"], opt["beta2"]), eps=opt["eps"],
                  weight_decay=opt["weight_decay"], fused=fused)
    width = model.config.num_attention_heads
    if not model.config.mu_elastic_hidden or width == 1:
        optim = torch.optim.AdamW(model.parameters(), **kwargs)
        model.configure_depth_optimizer(optim)
        return optim

    # For wider models each detached row shares storage with the packed parameter.
    # Embeddings, norm parameters and biases keep the base hyperparameters.
    sizes = tuple(range(1, width + 1))
    rows = {m.weight: m.weight.detach().split(sizes) for m in model.modules() if isinstance(m, TriangularLinear)}
    groups = [{"params": [parts[r - 1] for parts in rows.values()], "lr": lr / r,
               "weight_decay": opt["weight_decay"] * r} for r in sizes]
    groups[0]["params"].extend(p for p in model.parameters() if p not in rows)
    optim = torch.optim.AdamW(groups, **kwargs)

    def bind_gradients(optimizer, args, kwargs):
        for weight, parts in rows.items():
            grads = weight.grad.split(sizes) if weight.grad is not None else [None] * width
            for part, grad in zip(parts, grads, strict=True):
                part.grad = grad

    optim.register_step_pre_hook(bind_gradients)
    return optim


def trial_backend(requested, fp32_attention, parent):
    """Keep the original kernel on resume or extension, including checkpoints predating FlashAttention."""
    if parent is not None:
        prior = json.loads((parent / "trial.json").read_text()).get("attention_backend", "sdpa")
        if requested not in ("auto", prior):
            raise ValueError(f"Checkpoint requires attention_backend={prior}")
        requested = prior
    dtype = torch.float32 if fp32_attention else torch.bfloat16
    return resolve_backend(requested, torch.device("cuda"), dtype, 64)


def validation_batches(path):
    """Read the same 32,768 contiguous validation windows for every shape."""
    windows = np.memmap(path, mode="r", dtype="<u2", shape=(VAL_ROWS, LENGTH))
    val = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.int32))
    return val.view(-1, MICRO, LENGTH)


def train_chunks(directory, seed, steps, start=0, chunk_steps=CHUNK_STEPS):
    """Replay packed rows in accumulation, replica, microbatch order. Step is the loader cursor."""
    source = PackedSource("packed_bin", str(directory), "train", seed)
    ranks = []
    for rank in range(REPLICAS):
        rows = PackedRows(source, LENGTH, rank, REPLICAS, 0)
        if steps * ACCUM * MICRO > rows.total // REPLICAS:
            raise ValueError("Requested training budget exceeds a single pass through train.bin")
        if start:
            rows.load_state_dict({**rows.state_dict(), "row": start * ACCUM * MICRO})
        ranks.append(iter(rows))
    for offset in range(start, steps, chunk_steps):
        count = min(steps - offset, chunk_steps)
        train = torch.empty(count * ACCUM, REPLICAS, MICRO, LENGTH, dtype=torch.int32)
        for group in train:
            for target, rows in zip(group, ranks, strict=True):
                torch.stack([next(rows)["input_ids"] for _ in range(MICRO)], out=target)
        yield train.view(count, REPLICAS * ACCUM, MICRO, LENGTH)


def check_data(directory):
    """Verify the pinned manifest, validation windows and sampled 2.5B token prefix."""
    if (directory / "dataset_manifest.json").read_bytes() != grid.E0_MANIFEST.read_bytes():
        raise ValueError("Dataset manifest differs from the pinned E0 corpus")
    val = validation_batches(directory / "val.bin")
    if hashlib.sha256(val.numpy()).hexdigest() != grid.E0_VALIDATION:
        raise ValueError("Validation windows differ from E0")
    steps = STUDY["budgets"][0]["steps"]
    digest = ""
    for chunk in train_chunks(directory, grid.SEED, steps):
        for host in chunk:
            digest = update_digest(digest, host)
    if digest != grid.TRAIN_HASH[steps]:
        raise ValueError("Training tokens or sampling order differ from E0")
    print(f"Verified validation windows and {steps} training updates at seed {grid.SEED}")


def update_digest(digest, host):
    """Chain the int32 token IDs of one optimizer update in training order."""
    h = hashlib.sha256(bytes.fromhex(digest))
    h.update(host.numpy())
    return h.hexdigest()


def stream_batches(directory, seed, steps, start, digest):
    """Hash one update at a time so a resumed stream keeps the same fingerprint."""
    for chunk in train_chunks(directory, seed, steps, start):
        for host, device in zip(chunk, chunk.cuda(), strict=True):
            digest = update_digest(digest, host)
            yield device, digest


class MicrobatchBackward:
    """Optionally replay a static forward and backward into persistent .grad buffers."""

    def __init__(self, model, capture=False):
        self.model = model
        self.warmup = 3 if capture else None
        self.graph = None

    def _backward(self, ids, count):
        with torch.autocast("cuda", torch.bfloat16):
            loss = self.model(ids, labels=ids.long()).loss / count
        loss.backward()
        return loss.detach()

    def __call__(self, ids, count):
        if self.warmup is None:
            return self._backward(ids, count)
        if self.warmup:
            self.warmup -= 1
            return self._backward(ids, count)
        if self.graph is None:
            # Warmup uses real microbatches. Capture only records work, replay runs it once.
            self.ids = torch.empty_like(ids)
            self.graph = torch.cuda.CUDAGraph()
            self.count = count
            with torch.cuda.graph(self.graph):
                self.loss = self._backward(self.ids, count)
        if self.ids.shape != ids.shape or self.count != count:
            raise ValueError("CUDA graph replay requires fixed microbatch shape and accumulation count")
        self.ids.copy_(ids)
        self.graph.replay()
        return self.loss


@torch.no_grad()
def validate_windows(model, batches):
    """Return one NLL sum per contiguous validation window for paired resampling."""
    model.eval()
    losses = []
    with torch.autocast("cuda", torch.bfloat16, enabled=batches.is_cuda):
        for ids in batches:
            logits = model(ids).logits
            labels = F.pad(ids[:, 1:].long(), (0, 1), value=-100)
            nll = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction="none")
            losses.append(nll.view_as(ids).double().sum(dim=1))
    return torch.cat(losses).cpu().numpy()


def study_budget(steps):
    for budget in STUDY["budgets"]:
        if budget["steps"] == steps:
            return budget
    raise ValueError(f"Unknown individual study horizon {steps}")


def protected_steps(steps):
    """Retain every configured pre-cooldown state reachable on this schedule."""
    return frozenset(b["fork_after_step"] for b in STUDY["budgets"]
                     if b["steps"] <= steps and b["fork_after_step"] is not None)


def should_pause(args, step):
    """Pause only between optimizer updates, without changing the training horizon."""
    return step == args.pause_after or (
        args.pause_at is not None and step < args.steps and time.time() >= args.pause_at
    )


def fork_checkpoint(parent, record, *, cooldown=False):
    """Change only the horizon and branch from the shorter schedule's last stable checkpoint."""
    previous = json.loads((parent / "trial.json").read_text())
    ignored = {"output", "steps", "input_tokens", "train_sha256", "parent"}
    # A verified corpus may live at a different mount point on a second machine.
    if (record.get("manifest_sha256") == hashlib.sha256(grid.E0_MANIFEST.read_bytes()).hexdigest()
            and record.get("val_sha256") == grid.E0_VALIDATION):
        ignored.add("data")
    paired = {k: v for k, v in previous.items() if k not in ignored}
    if not previous.get("individual") or paired != {k: v for k, v in record.items() if k not in ignored}:
        raise ValueError("The parent and child settings do not match")
    if cooldown and record["steps"] >= previous["steps"]:
        raise ValueError("A cooldown branch requires a shorter training horizon")
    if not cooldown and record["steps"] <= previous["steps"]:
        raise ValueError("An extension requires a longer training horizon")
    step = study_budget(min(previous["steps"], record["steps"]))["fork_after_step"]
    if not step:
        raise ValueError("No pre-cooldown checkpoint defined at this horizon")
    return parent / f"step-{step}.pt", step


def write_state(path, model, optim, schedulers, step, digest):
    pending = path.with_suffix(".tmp")
    state = {
        "step": step, "config": model.config.to_dict(), "model": model.state_dict(),
        "optimizer": optim.state_dict(), "scheduler": schedulers.state_dict(),
        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        "train_sha256": digest,
    }
    torch.save(state, pending)
    pending.replace(path)
    print(f"Saved checkpoint after update {step} to {path.name}", flush=True)


def restore_state(path, model, optim, schedulers, expected_step=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["config"].setdefault("attention_backend", "sdpa")
    state["config"].setdefault("row_init_std", None)
    state["config"].setdefault("init_reference_depth", None)
    state["config"].setdefault("mu_elastic_hidden", False)
    state["config"].setdefault("rope_theta", 10000.0)
    state["config"].setdefault("position_embedding_type", "learned_absolute")
    current = model.config.to_dict()
    # The historical grid launched from a frozen copy of the same JSON.
    for cfg in (state["config"], current):
        cfg.pop("_name_or_path", None)
    if state["config"] != current:
        raise ValueError("Model config changed since the checkpoint")
    if expected_step is not None and state["step"] != expected_step:
        raise ValueError("Expected the protected pre-cooldown checkpoint")
    if state["scheduler"]["last_epoch"] != state["step"]:
        raise ValueError("Checkpoint scheduler and training step disagree")
    model.load_state_dict(state["model"])
    optim.load_state_dict(state["optimizer"])
    # TorchTitan's LambdaLR retains the new horizon when loading the parent's schedule position.
    schedulers.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state.get("train_sha256", "")


def training_record(args, model, optim, val, origin, flash_version):
    """Keep the exact metadata format used by the original 20B checkpoints."""
    cfg = model.config
    lr = grid.PEAK[args.depth]
    micro = grid.MICROBATCHES[args.width][args.depth]
    return {
        "data": str(args.data), "output": str(args.output), "lr": lr, "seed": grid.SEED,
        "width": cfg.num_attention_heads, "depth": args.depth, "residual": cfg.residual_mode,
        "steps": args.steps, "confirm": False, "optimizer": {**STUDY["optimizer"], "lr": lr},
        "schedule": STUDY["lr_scheduler"], "input_tokens": args.steps * INPUTS,
        "validation_targets": val.numel() - val.numel() // LENGTH, "validation_subset": "full",
        "params": sum(p.numel() for p in model.parameters()), "scale": cfg.residual_scale,
        "adam_eps": [g["eps"] for g in optim.param_groups], "train_sha256": None,
        "val_sha256": hashlib.sha256(val.numpy()).hexdigest(),
        "manifest_sha256": hashlib.sha256((args.data / "dataset_manifest.json").read_bytes()).hexdigest(),
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "row_init_std": cfg.row_init_std, "microbatch_size": micro,
        "gradient_accumulation_steps": WINDOWS_PER_UPDATE // micro, "e0": True,
        "position_embedding_type": cfg.position_embedding_type, "rope_theta": cfg.rope_theta,
        "init_reference_depth": cfg.init_reference_depth, "output_init_scale": cfg.output_init_scale,
        "embedding_std": cfg.initializer_range, "mu_elastic_hidden": cfg.mu_elastic_hidden,
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "adam_groups": [[g["initial_lr"], g["weight_decay"]] for g in optim.param_groups],
        "cuda_graph": True, "attention_backend": cfg.attention_backend, "flash_attn_version": flash_version,
        "individual": True, "parent": str(origin) if origin else None, "max_norm": STUDY["max_norm"],
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "input_layout": [ACCUM, REPLICAS, MICRO, LENGTH], "train_hash_scheme": "sha256-chain-per-update",
        "init_sha256": hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes()
                                             for p in model.parameters())).hexdigest(),
    }


def train(args):
    import flash_attn
    from torchtitan.components.lr_scheduler import build_lr_schedulers

    if (args.data / "dataset_manifest.json").read_bytes() != grid.E0_MANIFEST.read_bytes():
        raise ValueError("Use the pinned E0 FineWeb-Edu corpus")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checkpoint = args.output / "resume.pt"
    settings = args.output / "trial.json"
    resume = checkpoint.is_file()
    if args.output.exists() and not resume:
        raise ValueError(f"Missing resume checkpoint in {args.output}")
    origin = args.cooldown_from or args.extend_from
    parent = args.output if resume else origin
    backend = trial_backend("flash_attn", False, parent)
    micro = grid.MICROBATCHES[args.width][args.depth]
    torch.manual_seed(grid.SEED)
    cfg = trial_config(args.width // grid.MODEL["width_block_size"], args.depth, attention_backend=backend)
    model = AutoModelForCausalLM.from_config(cfg).cuda().train()
    model.fused_ce_tokens = micro * LENGTH
    model.compile_blocks()
    optim = build_optimizer(model, grid.PEAK[args.depth], STUDY["optimizer"])
    job = SimpleNamespace(training=SimpleNamespace(steps=args.steps),
                          lr_scheduler=SimpleNamespace(**STUDY["lr_scheduler"]))
    schedulers = build_lr_schedulers([optim], job)
    val = validation_batches(args.data / "val.bin")
    record = training_record(args, model, optim, val, origin, flash_attn.__version__)
    if record["val_sha256"] != grid.E0_VALIDATION:
        raise ValueError("Validation windows differ from E0")
    start_step, digest = 0, ""
    if resume:
        previous = json.loads(settings.read_text())
        record["parent"] = previous["parent"]
        if previous != record:
            raise ValueError("Cannot resume with different settings or data")
        start_step, digest = restore_state(checkpoint, model, optim, schedulers)
    else:
        if origin:
            source, expected = fork_checkpoint(origin, record, cooldown=args.cooldown_from is not None)
            start_step, digest = restore_state(source, model, optim, schedulers, expected)
            if not digest or any(group["lr"] != group["initial_lr"] for group in optim.param_groups):
                raise ValueError("Branching requires a stable LR and training fingerprint")
        args.output.mkdir(parents=True, exist_ok=False)
        cfg.save_pretrained(args.output)
        settings.write_text(json.dumps(record, indent=2) + "\n")
        if args.extend_from:
            write_state(args.output / source.name, model, optim, schedulers, start_step, digest)
    if args.pause_after is not None and args.pause_after <= start_step:
        raise ValueError("--pause-after must be later than the saved step")
    forks = protected_steps(args.steps)
    val = val.cuda()
    updates = stream_batches(args.data, grid.SEED, args.steps, start_step, digest)
    backward = MicrobatchBackward(model, capture=True)
    start = time.monotonic()
    for step, (batches, digest) in enumerate(updates, start_step + 1):
        if step in grid.TRAIN_HASH and digest != grid.TRAIN_HASH[step]:
            raise ValueError(f"Training token order differs from E0 at update {step}")
        batches = microbatches(batches, micro)
        model.zero_grad(set_to_none=False)
        total = torch.zeros((), device="cuda")
        for ids in batches:
            total += backward(ids, len(batches))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), STUDY["max_norm"], error_if_nonfinite=True)
        lr = optim.param_groups[0]["lr"]
        optim.step()
        schedulers.step()
        pause = should_pause(args, step)
        if step == start_step + 1 or step % 32 == 0 or step in forks or step == args.steps or pause:
            print(f"step={step} lr={lr:.6g} train_ce={total.item():.5f} grad_norm={norm.item():.4f} "
                  f"elapsed={time.monotonic() - start:.1f}", flush=True)
        if step in forks and not (args.output / f"step-{step}.pt").exists():
            write_state(args.output / f"step-{step}.pt", model, optim, schedulers, step, digest)
        if pause or step % 256 == 0 or step in (1, args.steps):
            write_state(checkpoint, model, optim, schedulers, step, digest)
            if pause:
                return
    if args.steps in grid.TRAIN_HASH and digest != grid.TRAIN_HASH[args.steps]:
        raise ValueError("Training token order differs from E0")
    model.save_pretrained(args.output)
    nll = validate_windows(model, val)
    if nll.size != VAL_ROWS or not np.isfinite(nll).all():
        raise ValueError("Incomplete or non-finite validation")
    scores = nll.reshape(-1, MICRO).mean(axis=1) / (LENGTH - 1)
    np.save(args.output / "val_nll.npy", nll)
    np.save(args.output / "val_ce.npy", scores)
    result = dict(validation_ce=float(scores.mean()), perplexity=math.exp(scores.mean()), train_sha256=digest,
                  step=args.steps, peak_memory_bytes=torch.cuda.max_memory_allocated())
    pending = args.output / "result.tmp"
    pending.write_text(json.dumps(result) + "\n")
    pending.replace(args.output / "result.json")
    print(json.dumps(result), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=grid.MICROBATCHES, help="Hidden channels")
    parser.add_argument("--depth", type=int, choices=grid.DEPTHS)
    parser.add_argument("--data", type=Path, default=grid.default_data())
    parser.add_argument("--root", type=Path, help="Output root for this budget")
    parser.add_argument("--steps", type=int, choices=[b["steps"] for b in STUDY["budgets"]], default=grid.STEPS)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument("--extend-from", type=Path, help="Extend a matching shorter schedule before cooldown")
    origin.add_argument("--cooldown-from", type=Path, help="Finish a shorter schedule from a longer run")
    pause = parser.add_mutually_exclusive_group()
    pause.add_argument("--pause-at", type=int, metavar="UNIX_SECONDS", help="Checkpoint and stop after this time")
    pause.add_argument("--pause-after", type=int, help="Checkpoint and stop after this update")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-data", action="store_true", help="Replay the pinned validation and 2.5B training samples")
    action.add_argument("--run", action="store_true", help="Train or resume. Otherwise preview only")
    args = parser.parse_args(argv)
    args.data = args.data.resolve()
    if args.check_data:
        return check_data(args.data)
    if args.width is None or args.depth is None:
        parser.error("Choose --width and --depth")
    if args.pause_after is not None and not 0 < args.pause_after < args.steps:
        parser.error("--pause-after must be an intermediate update")
    if args.pause_at is not None and args.pause_at <= time.time():
        parser.error("--pause-at must be in the future")
    root = grid.ROOT if args.steps == grid.STEPS else grid.ROOT.parent / f"grid_{args.steps}"
    root = (args.root or root).resolve()
    args.output = grid.output_path(root, args.width, args.depth)
    for name in ("extend_from", "cooldown_from"):
        parent = getattr(args, name)
        if parent:
            setattr(args, name, parent.resolve())
            if parent.resolve() == args.output:
                parser.error("Use a separate output directory for the new schedule")
    if (args.output / "result.json").is_file():
        ce = grid.score(args.output, args.width, args.depth, args.steps)
        print(f"Complete {args.output}  validation NLL={ce:.8f}")
        return
    print(f"width={args.width} depth={args.depth} lr={grid.PEAK[args.depth]:.10g} steps={args.steps} "
          f"microbatch={grid.MICROBATCHES[args.width][args.depth]} seed={grid.SEED} output={args.output}")
    if not args.run:
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Each independent model uses one process")
    # Share the same claim as the original workers, including during checkpoint writes.
    import fcntl
    lock_dir = root / ".locks" / args.output.name
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / ".pool.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Training already in progress for {args.output}")
        if not (args.output / "result.json").is_file():
            train(args)


if __name__ == "__main__":
    main()
