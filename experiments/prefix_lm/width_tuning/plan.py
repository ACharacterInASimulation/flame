"""Generate proposed per-width comparisons. No trainer, cluster or checkpoint operations."""

import argparse
import csv
import math
import sys
from itertools import product
from statistics import mean

# Only the spacing is borrowed from published grids. These limits are study choices.
ANCHOR = 0.0024
REFERENCE = 0.0037
RATES = tuple(sorted([ANCHOR * 2**j for j in range(-3, 2)] + [REFERENCE]))
SEEDS = (45, 46)
PROBE_STEPS = 1144
WARMUP = 500
FULL_STEPS = 9537
BATCH = 262144
RULES = ("uniform", "row_init", "hidden")


def screen(rule="uniform", *, pilot=False):
    """One comparison per model, rate and paired seed. Do not count the shared K=1 control twice."""
    if rule not in RULES:
        raise ValueError(f"Unknown parameterization {rule}")
    widths = (1, 6, 12) if pilot else range(1, 13)
    for k, variant, rate, seed in product(widths, RULES if pilot else [rule], RATES, SEEDS):
        if pilot and k == 1 and variant == "row_init":
            continue
        yield {
            "trial": f"{variant}-k{k:02d}-d03-lr{rate:.4f}-s{seed}",
            "channels": 64 * k, "heads": k, "layers": 3, "scaling": variant,
            "base_lr": f"{rate:.4f}", "candidate": "reference" if rate == REFERENCE else "grid",
            "seed": seed, "warmup": WARMUP, "pause_at": PROBE_STEPS, "schedule_steps": FULL_STEPS,
            "screen_inputs": BATCH * PROBE_STEPS,
            "attention": "BF16 flash_attn, deterministic",
            "scope": "independent, single exit, tied head",
            "limits": "early ranking only, no late stability or depth transfer test",
        }


def rank(scores, seeds=SEEDS):
    """Rank one shape and one recipe by paired mean CE. None records an explicit training failure."""
    if not scores or any(not math.isfinite(rate) or rate <= 0 for rate in scores):
        raise ValueError("Supply positive finite rates")
    valid = {}
    for rate, by_seed in scores.items():
        if set(by_seed) != set(seeds):
            raise ValueError("Missing or unexpected seed, keep incomplete experiments pending")
        if any(ce is not None and (not math.isfinite(ce) or ce < 0) for ce in by_seed.values()):
            raise ValueError("Invalid CE, use None only for a documented failure")
        if None not in by_seed.values():
            valid[rate] = mean(by_seed.values())
    if not valid:
        raise ValueError("No candidate completed all seeds")
    return sorted(valid, key=lambda rate: (valid[rate], rate))


def refine(scores):
    """Advise one expansion or two log midpoints. Failed neighbors still bound the search."""
    if not set(RATES).issubset(scores):
        raise ValueError("Complete the proposed coarse grid and control first")
    best = rank(scores)[0]
    rates = sorted(scores)
    i = rates.index(best)
    if i in (0, len(rates) - 1):
        if len(rates) > len(RATES):
            return "unbracketed", ()
        return "expand", (best / 2 if i == 0 else best * 2,)
    return "refine", tuple(math.sqrt(best * r) for r in (rates[i - 1], rates[i + 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rule", choices=RULES, default="uniform")
    group.add_argument("--pilot", action="store_true", help="Compare three scaling rules at 64, 384 and 768")
    args = parser.parse_args()
    rows = list(screen(args.rule, pilot=args.pilot))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
