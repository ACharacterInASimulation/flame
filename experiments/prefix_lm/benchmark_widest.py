"""Time complete single-exit updates against parameter- and width-matched dense GPTs."""
import argparse
import gc
import statistics
import time

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from custom_models.prefix_lm.attention import resolve_backend, self_attention
from custom_models.prefix_lm.readout import single_exit_loss
from experiments.prefix_lm.benchmark import CONFIGS


def input_batches(args):
    """Load the same examples once. Only the input buffer copy is timed."""
    count = args.warmup + args.steps
    if args.packed_bin is None:
        return torch.randint(50257, (count, args.batch_size, args.seq_len), device="cuda")
    from flame.packed import PackedRows, PackedSource

    source = PackedSource("packed_bin", args.packed_bin, "train", seed=42)
    rows = iter(PackedRows(source, args.seq_len, rank=0, world_size=1, num_workers=0))
    tokens = torch.stack([next(rows)["input_ids"] for _ in range(count * args.batch_size)])
    if tokens.max().item() >= 50257:
        raise ValueError("The packed data contains IDs outside the GPT-2 vocabulary")
    return tokens.view(count, args.batch_size, args.seq_len).cuda()


class DenseBlock(nn.Module):
    def __init__(self, d, f, attention_backend):
        super().__init__()
        self.attention_backend = attention_backend
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, f), nn.Linear(f, d)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, t, 3, d // 64, 64)
        y = self_attention(qkv, None, self.attention_backend)
        x = x + self.out(y.reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.ln2(x)), approximate="tanh"))


class DenseGPT(nn.Module):
    """Same tied classifier, learned positions, 64-channel heads, GELU and 12 layers."""

    def __init__(self, d, f, attention_backend="auto"):
        super().__init__()
        self.embeddings = nn.Embedding(50257, d)
        self.positions = nn.Embedding(1024, d)
        self.layers = nn.Sequential(*(DenseBlock(d, f, attention_backend) for _ in range(12)))
        self.norm = nn.LayerNorm(d)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.embeddings(ids) + self.positions(positions)
        return single_exit_loss(self.norm(self.layers(x)), self.embeddings.weight, ids[:, 1:])

    def compile_blocks(self):
        for layer in self.layers:
            layer.compile(fullgraph=True)


def build_model(name, attention_backend="auto"):
    if name == "gpt":
        # Round the FFN to a multiple of 32 to match the packed parameter count.
        return DenseGPT(640, 2144, attention_backend)
    if name == "gpt2":
        return DenseGPT(768, 3072, attention_backend)
    mode = name.removesuffix("_ref")
    cfg = AutoConfig.from_pretrained(CONFIGS / f"gpt2_small_widest_{mode}.json", attention_backend=attention_backend)
    if name.endswith("_ref"):
        cfg.fuse_attnres = cfg.fuse_hierarchical_norm = False
        cfg.triangular_backend = "packed"
    if (cfg.exit_widths != [12] or cfg.exit_depths != [12] or cfg.membership_normalized_gradients
            or cfg.loss_type != "cross_entropy" or cfg.attnres_group_sublayers != 1):
        raise ValueError("This comparison requires the single widest exit with ordinary CE and no grouping")
    return AutoModelForCausalLM.from_config(cfg)


def measure(name, batches, args):
    if args.compile:
        torch.compiler.reset()
    gc.collect()
    torch.manual_seed(42)
    model = build_model(name, args.attention_backend).cuda().train()
    if args.compile:
        model.compile_blocks()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1,
                                  fused=True, capturable=args.cuda_graph)
    ids = torch.empty_like(batches[0])
    dense = isinstance(model, DenseGPT)
    offsets = None
    if args.segmented:
        offsets = torch.arange(0, ids.numel() + 1, ids.size(1), device=ids.device, dtype=torch.int32)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            tokens = ids.view(1, -1) if args.segmented else ids
            loss = model(ids) if dense else model(tokens, labels=tokens, cu_seqlens=offsets).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.detach(), norm

    for batch in batches[:args.warmup]:
        ids.copy_(batch)
        loss, norm = step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if args.cuda_graph:
        # Capture on a side stream. Refill the fixed input buffer before every replay.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            loss, norm = step()
    torch.cuda.synchronize()
    elapsed = []
    for batch in batches[args.warmup:]:
        start = time.perf_counter()
        ids.copy_(batch)
        if args.cuda_graph:
            graph.replay()
        else:
            loss, norm = step()
        torch.cuda.synchronize()
        elapsed.append(time.perf_counter() - start)
        if not torch.isfinite(loss).item() or not torch.isfinite(norm).item():
            raise RuntimeError(f"{name} had a non-finite loss or gradient")
    seconds = statistics.median(elapsed)
    peak = torch.cuda.max_memory_allocated() / 2**30
    final_loss = loss.item()
    if args.profile and not dense:
        # Profile only after collecting timing and memory results.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            for _ in range(5):
                if args.cuda_graph:
                    graph.replay()
                else:
                    step()
            torch.cuda.synchronize()
        for event in profile.key_averages():
            if event.key.startswith(("_mix_forward", "_mix_backward", "_hierarchical_norm", "_convert_weight")):
                print(f"  {name} {event.key} {event.count / 5:g} calls/update, "
                      f"{event.self_device_time_total / 5000:.3f} ms/update", flush=True)
    return sum(p.numel() for p in model.parameters()), seconds * 1000, ids.numel() / seconds, peak, final_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--packed-bin", help="Flame packed_bin directory with GPT-2 tokens. Defaults to random IDs.")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda-graph", action="store_true", help="Capture the entire benchmark step, including AdamW")
    parser.add_argument("--reference", action="store_true", help="Also time unfused prefix RMS mixing and hierarchical LN")
    parser.add_argument("--profile", action="store_true", help="Time prefix kernels over five extra updates")
    parser.add_argument("--attention-backend", choices=("auto", "flash_attn", "sdpa"), default="auto")
    parser.add_argument("--deterministic", action="store_true", help="Use the individual trainer's deterministic backward")
    parser.add_argument("--segmented", action="store_true",
                        help="Flatten rows into one packed prefix batch with explicit document boundaries")
    args = parser.parse_args()
    if min(args.batch_size, args.steps, args.warmup) < 1 or not 2 <= args.seq_len <= 1024:
        parser.error("Use positive batch, step and warmup counts and a sequence length in [2, 1024]")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA device is required")
    if args.cuda_graph and args.warmup < 3:
        parser.error("CUDA graph capture needs at least three warmup steps")
    torch.use_deterministic_algorithms(args.deterministic)
    args.attention_backend = resolve_backend(args.attention_backend, torch.device("cuda"), torch.bfloat16, 64)
    names = ["preln", "attnres"] if args.segmented else ["gpt", "gpt2", "preln", "attnres"]
    if args.reference:
        names += ["preln_ref", "attnres_ref"]
    print(torch.cuda.get_device_name(), torch.__version__, vars(args), flush=True)
    print(f"model              params   ms/step    input tok/s  % of {names[0]}  peak GiB   final CE", flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(42)
        batches = input_batches(args)
        for name in names:
            params, ms, tps, gib, loss = measure(name, batches, args)
            if name == names[0]:
                baseline = tps
            print(f"{name:12} {params:12,d} {ms:9.2f} {tps:14,.0f} {100 * tps / baseline:9.1f} "
                  f"{gib:9.3f} {loss:10.5f}", flush=True)


if __name__ == "__main__":
    main()
