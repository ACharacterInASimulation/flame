"""Compare peak learning rates or CompleteP on paired data, keeping seeds separate."""
import argparse
import json
from pathlib import Path

import numpy as np

MATCHED_FIELDS = (
    "width", "depth", "steps", "params", "schedule",
    "manifest_sha256", "val_sha256", "input_tokens", "validation_targets",
)


def read_trial(directory):
    meta = json.loads((directory / "trial.json").read_text())
    if meta.get("individual"):
        result = json.loads((directory / "result.json").read_text())
        if result["step"] != meta["steps"] or not result["train_sha256"]:
            raise ValueError(f"Incomplete training fingerprint in {directory}")
        meta["train_sha256"] = result["train_sha256"]
    scores = np.load(directory / "val_ce.npy", allow_pickle=False)
    if scores.ndim != 1 or scores.size * 4 * 1023 != meta["validation_targets"] or not np.isfinite(scores).all():
        raise ValueError(f"Incomplete validation scores in {directory}")
    return meta, scores


def paired_blocks(first, second, *, completep=False):
    """Use 32-window blocks for full validation and 256 source windows for the subset screens."""
    a, x = read_trial(first)
    b, y = read_trial(second)
    for key in ("seed", "train_sha256", *MATCHED_FIELDS):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched {key} for {first} and {second}")
    for key in ("init_sha256", "max_norm", "input_layout", "train_hash_scheme"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Mismatched {key} for {first} and {second}")
    if (completep or a["lr"] != b["lr"]) and a.get("fp32_attention", False) != b.get("fp32_attention", False):
        raise ValueError("Cannot change attention precision during an LR or CompleteP comparison")
    if completep:
        if (a["residual"], b["residual"]) != ("add", "completep") or a["depth"] <= 3:
            raise ValueError("Compare ordinary pre-LN first and CompleteP second at depth greater than three")
        if a["lr"] != b["lr"] or a["optimizer"] != b["optimizer"]:
            raise ValueError("CompleteP controls must share the same optimizer and learning rate")
        eps = a["optimizer"]["eps"]
        scale = 3 / a["depth"]
        if (a["scale"], b["scale"]) != (1.0, scale) or a["adam_eps"] != [eps] or b["adam_eps"] != [eps, eps * scale]:
            raise ValueError("Unexpected CompleteP residual multiplier or Adam epsilon")
    else:
        for key in ("residual", "scale", "adam_eps"):
            if a[key] != b[key]:
                raise ValueError(f"Mismatched {key} for {first} and {second}")
        if {**a["optimizer"], "lr": b["lr"]} != b["optimizer"]:
            raise ValueError("The optimizer must match except for the peak learning rate")
    if a.get("individual") and x.size == 8192:
        return a, b, (x - y).reshape(-1, 8).mean(axis=1)
    if x.size not in (1024, 7168):
        raise ValueError("Expected 4,096 screening or 28,672 confirmation windows")
    return a, b, (x - y).reshape(128, -1).mean(axis=1)


def compare(pairs, *, completep=False):
    """Resample the same validation blocks for every seed. Positive deltas favor the second trial."""
    results = {}
    settings = None
    for first, second in pairs:
        a, b, blocks = paired_blocks(first, second, completep=completep)
        key = (a["lr"], b["lr"], a["optimizer"], a["residual"], a["scale"], a["adam_eps"],
               a.get("fp32_attention", False), b.get("fp32_attention", False), *(a[k] for k in MATCHED_FIELDS))
        if settings is not None and key != settings:
            raise ValueError("All pairs must use the same experiment settings and learning-rate order")
        settings = key
        if a["seed"] in results:
            raise ValueError("Duplicate training seed")
        results[a["seed"]] = blocks
    if not results:
        raise ValueError("Provide at least one pair")
    if len(results) > 1:
        results["mean"] = np.mean(list(results.values()), axis=0)
    nblocks = len(next(iter(results.values())))
    draws = np.random.default_rng(42).integers(0, nblocks, size=(2000, nblocks))
    return {
        seed: (blocks.mean(), *np.quantile(blocks[draws].mean(axis=1), [0.025, 0.975]))
        for seed, blocks in results.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completep", action="store_true", help="Compare pre-LN to CompleteP at the same LR")
    parser.add_argument("--pair", type=Path, nargs=2, metavar=("FIRST", "SECOND"), action="append", required=True,
                        help="Two local trial directories. Repeat for more seeds in the same LR order.")
    args = parser.parse_args()
    print("seed\tce_first_minus_second\tvalidation_p025\tvalidation_p975")
    for seed, (delta, low, high) in compare(args.pair, completep=args.completep).items():
        print(f"{seed}\t{delta:.7f}\t{low:.7f}\t{high:.7f}")


if __name__ == "__main__":
    main()
