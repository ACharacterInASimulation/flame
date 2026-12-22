"""Print the independent model grid at its first (2.5B) endpoint, without starting workers."""

import argparse
from itertools import product

from experiments.prefix_lm import costs

SEED = costs.STUDY["initial_seed"]
REPEATS = costs.STUDY["confirmation_seeds"]
STEPS = costs.STUDY["budgets"][0]["steps"]
PROBE = costs.STUDY["experiments"]["E0"]["lr_probe"]
RATES = PROBE["confirmation_lrs"]
MODES = ("add", "completep")
GRID_MODE = "completep"
GRID_LR = 0.0037
INPUTS = STEPS * 256 * costs.N
TABLE = costs.HERE / "individual_models.tsv"


def trial(stage, k, d, mode, lr, seed=SEED):
    """Use one canonical run at the base depth, where both recipes are identical."""
    if d == PROBE["preln"]["completep_base_depth"]:
        mode = "add"
    shape = costs.cost(k, d, "add")
    embeddings = (costs.V + costs.MODEL["max_position_embeddings"]) * shape["hidden"]
    return {
        "stage": stage,
        "run_id": f"S{k:02d}x{d:02d}-{mode}-lr{lr}-s{seed}",
        "width": k,
        "depth": d,
        "hidden": shape["hidden"],
        "ffn": shape["ffn"],
        "residual": mode,
        "peak_lr": lr,
        "seed": seed,
        "steps": STEPS,
        "params": shape["active_nonembedding_params"] + embeddings,
        "active_nonembedding_params": shape["active_nonembedding_params"],
        "body_flops_per_token": shape["body_flops"],
        "forward_flops_per_token": shape["total_flops"],
        "approx_train_flops": 3 * shape["total_flops"] * INPUTS,
    }


def calibration(lr):
    for mode, rate in product(MODES, RATES):
        yield trial("depth", 6, 12, mode, rate)
    for k, rate in product((6, 12), RATES):
        yield trial("rate", k, 3, "add", rate)
    for mode in MODES:
        yield trial("wide", 12, 12, mode, lr)
    for seed, mode in product(REPEATS, MODES):
        yield trial("repeat", 6, 12, mode, lr, seed)


def grid(mode, lr):
    """Count compatible calibration endpoints once, then fill the matched-cost brackets first."""
    stages = {
        "depth": [(6, 12)],
        "rate": [(6, 3), (12, 3)],
        "wide": [(12, 12)],
        "narrow": [(1, 3), (1, 12)],
        "anchors": [(3, 12), (4, 3), (5, 3), (2, 3), (4, 12)],
        "middle": product(range(1, 6), (6, 9)),
    }
    remaining = set(product(costs.WIDTHS, costs.DEPTHS))
    for stage, shapes in stages.items():
        for k, d in shapes:
            remaining.remove((k, d))
            yield trial(stage, k, d, mode, lr)
    # Start the largest remaining models first when workers become available.
    rows = [trial("finish", k, d, mode, lr) for k, d in remaining]
    yield from sorted(
        rows, key=lambda row: (-row["forward_flops_per_token"], row["run_id"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lr", type=float, choices=RATES, default=GRID_LR, help="Common peak LR"
    )
    parser.add_argument(
        "--residual",
        choices=MODES,
        default=GRID_MODE,
        help="Pre-LN recipe for the grid",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--calibration",
        action="store_true",
        help="Print the comparisons, including reusable rows",
    )
    output.add_argument(
        "--check",
        action="store_true",
        help="Compare the grid with individual_models.tsv",
    )
    args = parser.parse_args()
    costs.validate()
    rows = calibration(args.lr) if args.calibration else grid(args.residual, args.lr)
    content = costs.tsv(list(rows))
    if args.check:
        if TABLE.read_text() != content:
            raise SystemExit(f"Grid differs from {TABLE.name}")
        print(f"Checked {TABLE.name}")
    else:
        print(content, end="")
