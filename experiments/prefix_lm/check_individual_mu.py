"""Inspect μ-Elastic assumptions on separate, single-exit Prefix-LMs. CPU only, no training updates."""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from custom_models.prefix_lm.layers import TriangularLinear
from experiments.prefix_lm import tune_depth


def rms(x):
    return x.square().mean().sqrt().item()


def observe(module, inputs, output):
    """Retain one input per projection. The model is used once, with zero initial biases."""
    module.sample = inputs[0].detach()
    if module.factor != 1:
        # Apply the FFN multiplier to Wx only, leaving the bias gradient unscaled.
        return output * module.factor + (1 - module.factor) * module.bias.flatten()


@torch.no_grad()
def prepare(model, rule):
    """Keep the same independent Gaussian draws. Change only the hidden weight scales."""
    for module in model.modules():
        if not isinstance(module, TriangularLinear):
            continue
        assert not module.bias.count_nonzero()
        expansion = module.in_block // 64
        module.factor = 1 / expansion if rule == "hidden" else 1
        if rule != "uniform":
            # row_init holds the first row fixed, including FFN down. The
            # hidden alternative also applies Table 1's expansion correction.
            gain = expansion if rule == "hidden" else 1
            sizes = tuple(range(1, module.max_blocks + 1))
            for r, row in enumerate(module.weight.split(sizes), 1):
                row.mul_(math.sqrt(gain / r))
        module.register_forward_hook(observe)


@torch.no_grad()
def diagnostics(model, ids, rule, eps):
    """Hold x fixed in Appendix C.2, Eqs. 16–20. Report just the adaptive part per unit base LR."""
    k = model.config.num_attention_heads
    h = model.model.norm.sample[:, :-1]
    # Each of these vocabulary rows is independent of the hidden states at initialization,
    # even under tying, since no input in the sequence looks it up.
    absent = torch.ones(model.config.vocab_size, dtype=torch.bool)
    absent[ids.long()] = False
    rows = model.lm_head.weight[absent.nonzero().flatten()[:1024]]
    logits = F.linear(h, rows)
    prefix = {
        "k": k, "scaling": rule,
        "hidden_rms": rms(h), "absent_logit_rms": rms(logits),
        "conditional_logit_rms": model.config.initializer_range * math.sqrt(64 * k) * rms(h),
    }
    for name, module in model.named_modules():
        if not isinstance(module, TriangularLinear):
            continue
        for r in range(1, k + 1):
            n = r * module.in_block
            x = module.sample[:, :-1, :n]
            tiles = slice(r * (r - 1) // 2, r * (r + 1) // 2)
            w = module.weight[tiles].view(module.out_block, n)
            g = module.weight.grad[tiles].view_as(w)
            # Bias-corrected Adam on the first step, using the actual clipped gradient.
            direction = g / (g.abs() + eps)
            q = r if rule == "hidden" else 1
            yield {
                **prefix, "projection": name, "r": r, "fan_in": n, "input_rms": rms(x),
                "preactivation_rms": module.factor * rms(F.linear(x, w)),
                "adam_direction_rms": rms(direction),
                "direct_change_per_lr": module.factor * rms(F.linear(x, direction)) / q,
            }


def probe(ids, k, seed, rule, row_init_std=0.02):
    torch.manual_seed(seed)
    config = tune_depth.trial_config(k, 3, "add", row_init_std=row_init_std if rule == "row_init" else None)
    model = AutoModelForCausalLM.from_config(config).train()
    assert config.exit_widths == [k] and config.exit_depths == [3]
    assert model.lm_head.weight is model.model.embeddings.weight
    assert not config.membership_normalized_gradients and config.loss_type == "cross_entropy"
    # The trainer now handles row_init. Only the coupled hidden-layer ablation needs manual scaling.
    prepare(model, "uniform" if rule == "row_init" else rule)
    model.model.norm.register_forward_hook(lambda module, args, y: setattr(module, "sample", y.detach()))
    recipe = tune_depth.tomllib.loads((tune_depth.CONFIGS / tune_depth.STUDY["job"]).read_text())
    model(ids, labels=ids.long()).loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["training"]["max_norm"], error_if_nonfinite=True)
    yield from diagnostics(model, ids, rule, recipe["optimizer"]["eps"])


def summarize(records):
    """Pool RMS over layers within one seed, preserving the two extreme rows."""
    first = records[0]
    k = first["k"]
    result = {key: first[key] for key in ("k", "scaling", "hidden_rms", "absent_logit_rms")}
    for suffix in ("attn.qkv", "attn.out", "mlp.up", "mlp.down"):
        for label, row in (("first", 1), ("last", k)):
            entries = [rec for rec in records if rec["projection"].endswith(suffix) and rec["r"] == row]
            for field, metric in (("preactivation_rms", "rms"), ("direct_change_per_lr", "delta_per_lr")):
                result[f"{suffix}_{label}_{metric}"] = math.sqrt(sum(rec[field]**2 for rec in entries) / len(entries))
    return {key: f"{value:.8g}" if isinstance(value, float) else value for key, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--widths", type=int, nargs="+", choices=range(1, 13), default=[1, 6, 12])
    parser.add_argument("--rules", nargs="+", choices=("uniform", "row_init", "hidden"), default=["uniform", "hidden"])
    parser.add_argument("--row-init-std", type=float, nargs="+", help="First-row std values for --rules row_init")
    parser.add_argument("--summary", action="store_true", help="Report first and last rows for each seed and model")
    args = parser.parse_args()
    if args.row_init_std and args.rules != ["row_init"]:
        parser.error("--row-init-std requires --rules row_init")
    settings = [(rule, 0.02) for rule in args.rules]
    if args.row_init_std:
        settings = [("row_init", std) for std in args.row_init_std]
    torch.set_num_threads(1)
    writer = None
    for seed in args.seeds:
        ids = next(tune_depth.train_chunks(args.data, seed, 1))[0, 0, :1]
        for k in args.widths:
            for rule, std in settings:
                rows = probe(ids, k, seed, rule, std)
                if args.summary:
                    rows = [summarize(list(rows))]
                for record in rows:
                    if args.row_init_std:
                        record["row_init_std"] = std
                    if writer is None:
                        fields = ["seed", *record]
                        writer = csv.DictWriter(sys.stdout, fieldnames=fields, delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow({"seed": seed, **record})


if __name__ == "__main__":
    main()
