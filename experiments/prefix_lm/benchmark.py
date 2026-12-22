"""Compare classifiers and residual modes on the same synthetic BF16 microbatch."""
import argparse
import gc
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from custom_models.prefix_lm.readout import prefix_loss

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "prefix_lm"


def model_step(mode, cfg, ids, args):
    cfg.residual_mode = "add" if mode == "add" else "attnres"
    cfg.attnres_group_sublayers = 6 if mode == "block6" else 1
    cfg.fuse_triangular_linear = not args.torch_linear
    model = AutoModelForCausalLM.from_config(cfg).cuda().train()
    if args.compile:
        model.compile_blocks()
    optimizer = None
    if args.optimizer_step:
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=True)

    def step():
        with torch.autocast("cuda", torch.bfloat16):
            loss = model(ids, labels=ids).loss
        loss.backward()
        model.normalize_gradients_()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if optimizer is not None:
            optimizer.step()
        return loss.detach(), grad_norm

    return step, model.zero_grad


def readout_step(cfg, ids):
    shape = (*ids.shape, cfg.hidden_size)
    states = [torch.randn(shape, device="cuda", requires_grad=True) for _ in cfg.exit_depths]
    weight = torch.empty(cfg.vocab_size, cfg.hidden_size, device="cuda").normal_(std=cfg.initializer_range).requires_grad_()

    def step():
        with torch.autocast("cuda", torch.bfloat16):
            loss = prefix_loss(states, weight, ids[:, 1:], cfg.exit_widths, cfg.exit_depths, cfg.loss_type,
                               cfg.loss_chunk_tokens, cfg.fuse_prefix_loss, cfg.classifier_backend)
        loss.backward()
        return loss.detach(), None

    def clear():
        for x in (*states, weight):
            x.grad = None

    return step, clear


def measure(mode, cfg, ids, args):
    # Release cycles from previous compiled models before measuring their peers.
    gc.collect()
    torch.manual_seed(42)
    step, clear = readout_step(cfg, ids) if args.readout_only else model_step(mode, cfg, ids, args)
    elapsed = []
    for i in range(args.warmup + args.steps):
        clear()
        torch.cuda.synchronize()
        if i == args.warmup:
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated() if args.readout_only else 0
        start = time.perf_counter()
        loss, grad_norm = step()
        torch.cuda.synchronize()
        if i >= args.warmup:
            elapsed.append(time.perf_counter() - start)
        if not torch.isfinite(loss).item() or (grad_norm is not None and not torch.isfinite(grad_norm).item()):
            raise RuntimeError(f"{mode} had a non-finite loss or gradient")
    seconds = statistics.median(elapsed)
    gib = (torch.cuda.max_memory_allocated() - baseline) / 2**30
    backend = cfg.classifier_backend if cfg.fuse_prefix_loss else "torch"
    print(f"{mode:8} {backend:9} {seconds * 1000:8.1f} {ids.numel() / seconds:12,.0f} {gib:10.3f} {loss.item():10.6f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--joint", action="store_true", help="Use 12 widths at four depths with label-only CE")
    parser.add_argument("--classifier-backend", choices=["auto", "bmm", "parallel", "all"], default="auto",
                        help="With --joint, compare the streaming scan, original tiled BMM or parallel scan")
    parser.add_argument("--readout-only", action="store_true", help="Time loss and backward on synthetic exit states")
    parser.add_argument("--torch-loss", action="store_true", help="Force the PyTorch loss for all modes")
    parser.add_argument("--torch-linear", action="store_true", help="Use the dense masked PyTorch projection")
    parser.add_argument("--loss-chunk-tokens", type=int, help="Override the classifier token tile")
    parser.add_argument("--optimizer-step", action="store_true", help="Include a fused AdamW update")
    parser.add_argument("--compile", action="store_true", help="Compile each transformer block as in Flame")
    parser.add_argument("--mode", choices=["add", "full", "block6"], help="Run one residual mode")
    args = parser.parse_args()
    if args.classifier_backend != "auto" and (not args.joint or args.torch_loss):
        parser.error("classifier comparison requires --joint with the CUDA loss")
    if args.readout_only and (args.compile or args.optimizer_step or args.mode or args.torch_linear):
        parser.error("readout-only excludes the backbone, residual mode and optimizer")
    if args.loss_chunk_tokens is not None and args.loss_chunk_tokens <= 0:
        parser.error("loss-chunk-tokens must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA device is required")
    cfg = AutoConfig.from_pretrained(CONFIGS / ("gpt2_small.json" if args.joint else "gpt2_small_preln.json"))
    cfg.fuse_prefix_loss = not args.torch_loss
    if args.loss_chunk_tokens is not None:
        cfg.loss_chunk_tokens = args.loss_chunk_tokens
    if min(args.batch_size, args.steps) <= 0 or args.warmup < 0 or not 2 <= args.seq_len <= cfg.max_position_embeddings:
        parser.error("Check batch size, step counts and length against the model config")
    torch.manual_seed(42)
    ids = torch.randint(cfg.vocab_size, (args.batch_size, args.seq_len), device="cuda")
    print(f"{torch.cuda.get_device_name()}  PyTorch {torch.__version__}  BF16  {tuple(ids.shape)}")
    print(f"{cfg.loss_type} depths={cfg.exit_depths} tile={cfg.loss_chunk_tokens}")
    memory = "extra GiB" if args.readout_only else "peak GiB"
    print(f"mode     backend   median ms     tokens/s  {memory:>9}  last loss")
    modes = ["readout"] if args.readout_only else [args.mode] if args.mode else ("add", "full", "block6")
    backends = ("bmm", "auto", "parallel") if args.classifier_backend == "all" else [args.classifier_backend]
    for mode in modes:
        for backend in backends:
            cfg.classifier_backend = backend
            measure(mode, cfg, ids, args)


if __name__ == "__main__":
    main()
