"""One single-GPU peak LR trial for a fixed or shared width on packed FineWeb-Edu."""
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
from custom_models.prefix_lm.readout import single_exit_loss
from flame.packed import PackedRows, PackedSource

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "prefix_lm"
STUDY = json.loads((CONFIGS / "study.json").read_text())
# The staged sweep supplies its own shape, seed and horizon explicitly.
DEFAULTS = STUDY["standalone_defaults"]
LENGTH = 1024
MICRO = 4
REPLICAS = 4
ACCUM = 16
INPUTS = REPLICAS * ACCUM * MICRO * LENGTH
VAL_ROWS = 32768


def trial_config(width, depth, residual, *, all_widths=False, mng=False, fp32_attention=False,
                 attention_backend="auto", row_init_std=None, e0=False):
    if e0 and (residual != "add" or all_widths or mng or row_init_std is None):
        raise ValueError("E0 requires one additive pre-LN exit and an explicit hidden initialization")
    init = dict(position_embedding_type="rope", rope_theta=10000.0, init_reference_depth=6,
                initializer_range=0.02, tie_word_embeddings=True, mu_elastic_hidden=True) if e0 else {}
    variant = STUDY["residuals"]["add" if residual == "completep" else residual]
    cfg = AutoConfig.from_pretrained(
        CONFIGS / STUDY["model"], hidden_size=64 * width, intermediate_size=256 * width,
        num_attention_heads=width, num_key_value_heads=width, num_hidden_layers=depth,
        exit_widths=list(range(1, width + 1)) if all_widths else [width],
        exit_depths=[depth], triangular_backend="cublas",
        residual_mode=variant["residual_mode"], attnres_group_sublayers=variant["attnres_group_sublayers"] or 1,
        completep_base_depth=DEFAULTS["completep_base_depth"] if residual == "completep" else None,
        loss_type="cross_entropy", membership_normalized_gradients=mng, attention_backend=attention_backend,
        row_init_std=row_init_std, **init,
    )
    if fp32_attention:
        if attention_backend == "flash_attn":
            raise ValueError("FlashAttention does not support fp32_attention")
        if cfg.residual_mode != "add":
            raise ValueError("FP32 attention requires additive pre-LN")
        cfg.fp32_attention = True
    return cfg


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


def validation_batches(path, confirm=False, *, full=False):
    """Select disjoint rows inside the bounded validation range of val.bin."""
    if confirm and full:
        raise ValueError("Choose full validation or the confirmation subset")
    windows = np.memmap(path, mode="r", dtype="<u2", shape=(VAL_ROWS, LENGTH))
    if confirm:
        windows = windows.reshape(-1, 8, LENGTH)[:, 1:]
    elif not full:
        windows = windows[::8]
    val = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.int32))
    return val.view(-1, MICRO, LENGTH)


def train_chunks(directory, seed, steps, start=0, chunk_steps=64):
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


def read_manifest(directory):
    manifest = json.loads((directory / "dataset_manifest.json").read_text())
    if manifest["vocab_size"] != 50257 or manifest["eos_token_id"] != 50256:
        raise ValueError("Expected GPT-2 tokenization (vocab_size=50257, eos_token_id=50256)")
    return manifest


def trial_data(directory, seed, steps, confirm=False):
    """Preload short LR trials. Individual runs use the same order in bounded chunks."""
    manifest = read_manifest(directory)
    train = next(train_chunks(directory, seed, steps, chunk_steps=steps))
    val = validation_batches(directory / manifest["val_file"], confirm)
    return train, val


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
def validate(model, batches):
    """Score each configured width on the same hidden prefixes, one projection at a time."""
    model.eval()
    sizes = [w * model.config.width_block_size for w in model.config.exit_widths]
    losses = []
    with torch.autocast("cuda", torch.bfloat16, enabled=batches.is_cuda):
        for ids in batches:
            hidden = model.model(ids).last_hidden_state
            scores = [single_exit_loss(hidden[..., :size], model.lm_head.weight, ids[:, 1:]) for size in sizes]
            losses.append(scores[0] if len(scores) == 1 else torch.stack(scores))
    return torch.stack(losses).double().cpu().numpy()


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


def fork_checkpoint(parent, record):
    """Allow only a longer horizon with the same model, data, optimizer and warmup."""
    previous = json.loads((parent / "trial.json").read_text())
    ignored = {"output", "steps", "input_tokens", "train_sha256", "parent"}
    paired = {k: v for k, v in previous.items() if k not in ignored}
    if not previous.get("individual") or paired != {k: v for k, v in record.items() if k not in ignored}:
        raise ValueError("The parent and child settings do not match")
    step = study_budget(previous["steps"])["fork_after_step"]
    if not step or record["steps"] <= previous["steps"]:
        raise ValueError("An extension requires a longer training horizon")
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


def main():
    from torchtitan.components.lr_scheduler import build_lr_schedulers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int, choices=range(1, 13), default=DEFAULTS["width"])
    parser.add_argument("--all-widths", action="store_true", help="Supervise widths 1 through --width together")
    parser.add_argument("--mng", action="store_true", help="Normalize gradients by width membership before clipping")
    parser.add_argument("--fp32-attention", action="store_true",
                        help="Disable autocast for pre-LN attention, including normalization and both projections")
    parser.add_argument("--attention-backend", choices=("auto", "flash_attn", "sdpa"), default="auto")
    parser.add_argument("--row-init-std", type=float,
                        help="Base hidden std before row and optional E0 output scaling. Tied embeddings stay fixed")
    parser.add_argument("--e0", action="store_true", help="Use the six-layer reference initialization, RoPE and row AdamW")
    parser.add_argument("--weight-decay", type=float, help="Override the AdamW decay in the training recipe")
    parser.add_argument("--cuda-graph", action="store_true",
                        help="Replay forward and backward for constant-size gradient accumulation")
    parser.add_argument("--depth", type=int, choices=(3, 6, 9, 12), default=DEFAULTS["depth"])
    parser.add_argument("--residual", choices=("completep", "add", "block6", "full"), default="completep")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--individual", action="store_true",
                        help="Static study with fixed warmup, bounded full validation and protected forks")
    parser.add_argument("--extend-from", type=Path, help="Individual run directory containing the stable parent state")
    parser.add_argument("--confirm", action="store_true",
                        help="Use the longer schedule and score only windows withheld from LR screening")
    parser.add_argument("--pause-after", type=int, help="Save the complete trial state after this update and exit")
    parser.add_argument("--score-on-pause", action="store_true",
                        help="For an individual run, measure screening CE without shortening the LR schedule")
    parser.add_argument("--checkpoint-interval", type=int, help="Replace resume.pt every N steps without pausing")
    parser.add_argument("--save-final", action="store_true", help="Save the trained Hugging Face model before scoring")
    parser.add_argument("--resume", action="store_true", help="Continue an unfinished trial in its original directory")
    args = parser.parse_args()
    if args.e0 and (not args.individual or args.residual != "add" or args.row_init_std is None
                    or args.weight_decay is None):
        parser.error("--e0 requires --individual --residual add --row-init-std and --weight-decay")
    if args.weight_decay is not None and (not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("--weight-decay must be finite and nonnegative")
    if args.e0:
        # Keep BF16 operands. Truncating partial sums in the large vocabulary
        # backward GEMM amplified final norm gain errors in the FP64 audit.
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.individual:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        if args.confirm or args.all_widths or args.mng or args.residual not in ("add", "completep"):
            parser.error("--individual requires one additive pre-LN exit and full validation")
        if args.steps is None:
            args.steps = STUDY["budgets"][0]["steps"]
        fork = study_budget(args.steps)["fork_after_step"]
        args.save_final = True
        if args.checkpoint_interval is None:
            args.checkpoint_interval = 256
    elif args.extend_from:
        parser.error("--extend-from requires --individual")
    else:
        fork = None
    if args.steps is None:
        args.steps = DEFAULTS["confirmation_steps" if args.confirm else "steps"]
    if args.seed is None:
        args.seed = DEFAULTS["confirmation_seed" if args.confirm else "seed"]
    if args.steps < 1 or not 0 < args.lr < 1:
        parser.error("Use a positive update count and a peak learning rate in (0, 1)")
    if args.row_init_std is not None and (not math.isfinite(args.row_init_std) or args.row_init_std <= 0):
        parser.error("--row-init-std must be positive and finite")
    if args.checkpoint_interval is not None and args.checkpoint_interval < 1:
        parser.error("--checkpoint-interval must be positive")
    if args.pause_after is not None and not 0 < args.pause_after < args.steps:
        parser.error("--pause-after must be an intermediate update")
    if args.score_on_pause and (not args.individual or args.pause_after is None):
        parser.error("--score-on-pause requires --individual and --pause-after")
    checkpoint = args.output / "resume.pt"
    if args.resume:
        if not checkpoint.is_file() or (args.output / "result.json").exists():
            parser.error("--resume requires a paused, unfinished trial")
    parent = args.output if args.resume else args.extend_from
    args.attention_backend = trial_backend(args.attention_backend, args.fp32_attention, parent)
    print(f"Attention backend: {args.attention_backend}", flush=True)
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    cfg = trial_config(args.width, args.depth, args.residual, all_widths=args.all_widths, mng=args.mng,
                       fp32_attention=args.fp32_attention, attention_backend=args.attention_backend,
                       row_init_std=args.row_init_std, e0=args.e0)
    if not args.resume:
        cfg.save_pretrained(args.output)
    model = AutoModelForCausalLM.from_config(cfg).cuda().train()
    model.compile_blocks()
    recipe = tomllib.loads((CONFIGS / STUDY["job"]).read_text())
    opt = recipe["optimizer"]
    if args.weight_decay is not None:
        opt["weight_decay"] = args.weight_decay
    optim = build_optimizer(model, args.lr, opt)
    schedule = recipe["lr_scheduler"]
    if not args.individual:
        schedule["warmup_steps"] = max(1, round(schedule["warmup_steps"] * args.steps / STUDY["budgets"][0]["steps"]))
    job = SimpleNamespace(training=SimpleNamespace(steps=args.steps), lr_scheduler=SimpleNamespace(**schedule))
    schedulers = build_lr_schedulers([optim], job)
    if args.individual:
        manifest = read_manifest(args.data)
        val = validation_batches(args.data / manifest["val_file"], full=True)
        train = None
    else:
        train, val = trial_data(args.data, args.seed, args.steps, confirm=args.confirm)
    # Preserve exact metadata equality when resuming the original single-width trials.
    runtime_keys = {"pause_after", "score_on_pause", "resume", "checkpoint_interval", "save_final", "all_widths", "mng",
                    "individual", "extend_from", "fp32_attention", "attention_backend", "row_init_std", "cuda_graph",
                    "e0", "weight_decay"}
    meta = {
        **{k: v for k, v in vars(args).items() if k not in runtime_keys},
        "optimizer": {**opt, "lr": args.lr}, "schedule": schedule,
        "input_tokens": args.steps * INPUTS, "validation_targets": val.numel() - val.numel() // LENGTH,
        "validation_subset": "confirmation" if args.confirm else "screen",
        "params": sum(p.numel() for p in model.parameters()), "scale": cfg.residual_scale,
        "adam_eps": [group["eps"] for group in optim.param_groups],
        "train_sha256": hashlib.sha256(train.numpy()).hexdigest() if train is not None else None,
        "val_sha256": hashlib.sha256(val.numpy()).hexdigest(),
        "manifest_sha256": hashlib.sha256((args.data / "dataset_manifest.json").read_bytes()).hexdigest(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
    }
    if args.fp32_attention:
        meta["fp32_attention"] = True
    if args.row_init_std is not None:
        meta["row_init_std"] = args.row_init_std
    if args.e0:
        meta.update(e0=True, position_embedding_type=cfg.position_embedding_type, rope_theta=cfg.rope_theta,
                    init_reference_depth=cfg.init_reference_depth, output_init_scale=cfg.output_init_scale,
                    embedding_std=cfg.initializer_range, mu_elastic_hidden=cfg.mu_elastic_hidden,
                    bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    adam_groups=[(g["initial_lr"], g["weight_decay"]) for g in optim.param_groups])
    if args.cuda_graph:
        meta["cuda_graph"] = True
    if parent is None or "attention_backend" in json.loads((parent / "trial.json").read_text()):
        meta["attention_backend"] = args.attention_backend
    if args.attention_backend == "flash_attn":
        import flash_attn
        meta["flash_attn_version"] = flash_attn.__version__
    if args.all_widths or args.mng:
        meta.update(exit_widths=cfg.exit_widths, membership_normalized_gradients=cfg.membership_normalized_gradients)
    if args.individual:
        meta.update(
            individual=True, parent=args.extend_from, validation_subset="full",
            max_norm=recipe["training"]["max_norm"], deterministic=torch.are_deterministic_algorithms_enabled(),
            input_layout=[ACCUM, REPLICAS, MICRO, LENGTH], train_hash_scheme="sha256-chain-per-update",
            init_sha256=hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest(),
        )
    record = json.loads(json.dumps(meta, default=str))
    settings = args.output / "trial.json"
    start_step, digest = 0, ""
    if args.resume:
        previous = json.loads(settings.read_text())
        if args.individual and args.extend_from is None:
            record["parent"] = previous.get("parent")
        if previous != record:
            parser.error("Cannot resume with different settings or data")
        start_step, digest = restore_state(checkpoint, model, optim, schedulers)
    else:
        if args.extend_from:
            source, expected = fork_checkpoint(args.extend_from, record)
            start_step, digest = restore_state(source, model, optim, schedulers, expected)
            if not digest or any(group["lr"] != group["initial_lr"] for group in optim.param_groups):
                raise ValueError("Extension requires a stable LR and training fingerprint")
            print(f"Restored {source} at update {start_step}, beginning horizon {args.steps}", flush=True)
        settings.write_text(json.dumps(record, indent=2) + "\n")
    if args.pause_after is not None and args.pause_after <= start_step:
        parser.error("--pause-after must be later than the saved step")
    print(json.dumps(record), flush=True)
    val = val.cuda()
    if args.individual:
        updates = stream_batches(args.data, args.seed, args.steps, start_step, digest)
    else:
        updates = ((batches, "") for batches in train.cuda()[start_step:])
    backward = MicrobatchBackward(model, args.cuda_graph)
    start = time.monotonic()
    for step, (batches, digest) in enumerate(updates, start_step + 1):
        model.zero_grad(set_to_none=not args.cuda_graph)
        total = torch.zeros((), device="cuda")
        for ids in batches:
            total += backward(ids, len(batches))
        if cfg.membership_normalized_gradients:
            model.normalize_gradients_()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["training"]["max_norm"], error_if_nonfinite=True)
        lr = optim.param_groups[0]["lr"]
        optim.step()
        schedulers.step()
        if step == start_step + 1 or step % 32 == 0 or step in (fork, args.steps, args.pause_after):
            print(f"step={step} lr={lr:.6g} train_ce={total.item():.5f} grad_norm={norm.item():.4f} "
                  f"elapsed={time.monotonic() - start:.1f}", flush=True)
        if step == fork and not (args.output / f"step-{step}.pt").exists():
            write_state(args.output / f"step-{step}.pt", model, optim, schedulers, step, digest)
        if (step == args.pause_after or (args.checkpoint_interval and step % args.checkpoint_interval == 0)
                or (args.individual and step in (1, args.steps))):
            write_state(checkpoint, model, optim, schedulers, step, digest)
            if step == args.pause_after:
                if args.score_on_pause:
                    screen = val.view(-1, LENGTH)[::8].contiguous().view(-1, MICRO, LENGTH)
                    ce = float(validate(model, screen).mean())
                    if not math.isfinite(ce):
                        raise FloatingPointError("Non-finite validation loss at pause")
                    result = dict(step=step, validation_subset="screen", validation_ce=ce,
                                  validation_targets=screen.numel() - screen.numel() // LENGTH, train_sha256=digest)
                    (args.output / f"screen-{step}.json").write_text(json.dumps(result, indent=2) + "\n")
                    print(json.dumps(result), flush=True)
                return
    if args.save_final:
        model.save_pretrained(args.output)
    if args.individual:
        nll = validate_windows(model, val)
        if nll.size != VAL_ROWS:
            raise ValueError("Incomplete validation")
        np.save(args.output / "val_nll.npy", nll)
        scores = nll.reshape(-1, MICRO).mean(axis=1) / (LENGTH - 1)
    else:
        scores = validate(model, val)
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite validation loss")
    if scores.ndim == 1:
        np.save(args.output / "val_ce.npy", scores)
        result = {"validation_ce": float(scores.mean()), "perplexity": math.exp(scores.mean())}
    else:
        np.save(args.output / "width_ce.npy", scores)
        result = {"mean_validation_ce": float(scores.mean()),
                  "validation_ce_by_width": dict(zip(cfg.exit_widths, scores.mean(axis=0).tolist(), strict=True))}
    if args.individual:
        result.update(train_sha256=digest, step=args.steps, peak_memory_bytes=torch.cuda.max_memory_allocated())
    pending = args.output / "result.tmp"
    pending.write_text(json.dumps(result) + "\n")
    pending.replace(args.output / "result.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
