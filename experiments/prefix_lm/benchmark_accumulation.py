"""Time three-layer E0 updates on identical preloaded batches, including all 64 backwards."""
import argparse
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.prefix_lm.tune_depth import INPUTS, MicrobatchBackward, train_chunks, trial_config


def measure(batches, heads, backend, graph):
    torch.manual_seed(314)
    config = trial_config(heads, 3, "add", attention_backend=backend, row_init_std=0.01)
    model = AutoModelForCausalLM.from_config(config).cuda().train()
    model.compile_blocks()
    backward = MicrobatchBackward(model, graph)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0024 / 500, betas=(0.9, 0.95),
                                  weight_decay=0.1, fused=True)
    for i, batch in enumerate(batches, 1):
        optimizer.param_groups[0]["lr"] = 0.0024 * i / 500
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=not graph)
        loss = torch.zeros((), device="cuda")
        for ids in batch:
            loss += backward(ids, len(batch))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        print(heads, backend, graph, i, seconds * 1000, INPUTS / seconds, loss.item(), norm.item(), sep="\t", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=range(1, 13), required=True, help="Number of 64-channel heads")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    data = next(train_chunks(args.data, 314, 11, chunk_steps=11)).cuda()
    print("heads\tbackend\tcuda_graph\tupdate\tms\ttokens_per_s\tloss\tgrad_norm")
    for kernel, capture in [("sdpa", False), ("flash_attn", False), ("flash_attn", True)]:
        measure(data, args.width, kernel, capture)
