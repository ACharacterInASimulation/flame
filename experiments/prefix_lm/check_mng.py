"""Replay identical multi-width gradients through four AdamW optimizers during warmup."""
import argparse
import copy
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from experiments.prefix_lm import tune_depth

# First 16 updates of the 1B schedule, with all widths supervised at layer three.
PEAK_LR = 0.0041
WARMUP = 200


@torch.no_grad()
def relative_difference(initial, plain, scaled):
    """L2 distance between net parameter changes divided by the plain change norm."""
    distance = change = 0.0
    for start, a, b in zip(initial, plain.parameters(), scaled.parameters(), strict=True):
        distance += (b - a).square().sum(dtype=torch.float64)
        change += (a - start).square().sum(dtype=torch.float64)
    return (distance / change).sqrt().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    steps, seed, width = 16, 43, 12
    torch.manual_seed(seed)
    cfg = tune_depth.trial_config(width, 3, "completep", all_widths=True)
    reference = AutoModelForCausalLM.from_config(cfg).cuda().train()
    initial = [p.detach().clone() for p in reference.parameters()]
    train, _ = tune_depth.trial_data(args.data, seed, steps, confirm=True)
    recipe = tune_depth.tomllib.loads((tune_depth.CONFIGS / tune_depth.STUDY["job"]).read_text())
    opt = recipe["optimizer"]
    limit = recipe["training"]["max_norm"]
    # Only the clipped, unnormalized model supplies gradients. Replay before its in-place clip.
    variants = []
    for clip, mng in [(False, False), (False, True), (True, True), (True, False)]:
        model = reference if clip and not mng else copy.deepcopy(reference)
        model.config.membership_normalized_gradients = mng
        adam = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, betas=(opt["beta1"], opt["beta2"]),
                                 eps=opt["eps"], weight_decay=opt["weight_decay"], fused=True)
        variants.append((model, adam, clip, mng))
    reference.compile_blocks()
    norm_pairs = []
    for step, batches in enumerate(train.cuda(), 1):
        reference.zero_grad(set_to_none=True)
        for ids in batches:
            with torch.autocast("cuda", torch.bfloat16):
                loss = reference(ids, labels=ids.long()).loss / len(batches)
            loss.backward()
        norms = {}
        for model, adam, clip, mng in variants:
            if model is not reference:
                for dst, src in zip(model.parameters(), reference.parameters(), strict=True):
                    dst.grad = src.grad.detach().clone()
            if mng:
                model.normalize_gradients_()
            if clip:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
                norms["mng" if mng else "plain"] = norm.item()
            adam.param_groups[0]["lr"] = PEAK_LR * step / WARMUP
            adam.step()
        norm_pairs.append(norms)
        print(step, norms, flush=True)
    results = {"steps": steps, "input_tokens": steps * tune_depth.INPUTS, "seed": seed, "max_norm": limit}
    for key in ("plain", "mng"):
        results[f"{key}_clipped_steps"] = sum(n[key] > limit for n in norm_pairs)
    for clip in (False, True):
        models = {mng: m for m, _, c, mng in variants if c == clip}
        results["relative_l2_clip" if clip else "relative_l2_no_clip"] = relative_difference(
            initial, models[False], models[True])
    print(json.dumps(results))


if __name__ == "__main__":
    main()
