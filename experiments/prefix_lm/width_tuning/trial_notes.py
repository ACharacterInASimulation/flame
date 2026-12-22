"""Build a read-only inventory of the first Prefix-LM study, counting physical trials once."""

import argparse
import csv
import json
import sys
from pathlib import Path

# Historical outcomes from WIDTH64_RECOVERY.md. A later trial with the same
# shape or a different endpoint score must not inherit either label.
COLLAPSES = {
    "individual/grid-s42/S01x12-completep-lr0.0037-s42/2.5B": 7.6629948,
    "individual/grid-s42/diagnostics/width64/recovery-s42/bf16-lr0.0037/2.5B": 9.1504407,
}


def describe(path, trial):
    if "interrupted-800" in path.parts:
        return "interrupted", "exclude incomplete comparison"
    if "diagnostics" in path.parts:
        return "64 restart", "one seed at depth 3, partial LR by precision comparison"
    if "depth_tuning" in path.parts:
        if trial["steps"] == 384:
            return "short screen", "one width and seed, hand refinement, short schedule"
        if trial["depth"] == 6:
            return "depth check", "two rates at width 384, no deeper transfer test"
        return "384 confirmation", "two rates and seeds, short schedule"
    if "width_transfer" in path.parts:
        if trial.get("exit_widths"):
            return "joint MNG", "shared weights, no independent width ranking"
        return "width transfer", "only two nearby rates, ends before the observed 64 collapse"
    if "rate-s42" in path.parts:
        return "long LR check", "two rates at depth 3, one seed"
    if "depth-s42" in path.parts:
        return "long depth check", "two rates at width 384, one seed"
    return "individual grid", "single transferred LR, no within-shape comparison"


def attention_errors(root, table):
    # A few grid entries are links to previously run controls. Match the
    # physical directories so an archived failed run never inherits its replacement's score.
    grid = root / "individual/grid-s42"
    with (Path(__file__).resolve().parents[1] / "numerics" / table).open() as handle:
        return {
            (grid / row["model"]).resolve().parent: row["qk_rel"]
            for row in csv.DictReader(handle, delimiter="\t")
            if row["backend"] == "bf16_flash" and row["step"] == "9537"
        }


def inventory(root):
    seen = set()
    first = attention_errors(root, "endpoints.tsv")
    repeat = attention_errors(root, "repeat.tsv")
    for file in sorted(root.rglob("trial.json")):
        relative = file.relative_to(root).parts
        if relative[0] not in {"depth_tuning", "width_transfer"} and relative[:2] not in {
            ("individual", "grid-s42"), ("individual", "rate-s42"), ("individual", "depth-s42")
        }:
            continue
        physical = file.resolve()
        if physical in seen:
            continue
        seen.add(physical)
        path = file.parent.relative_to(root)
        trial = json.loads(file.read_text())
        config = json.loads(file.with_name("config.json").read_text())
        result_file = file.with_name("result.json")
        result = json.loads(result_file.read_text()) if result_file.exists() else {}
        group, limitation = describe(path, trial)
        joint = len(config["exit_widths"]) > 1
        attention = "FP32" if config.get("fp32_attention") else "BF16 autocast"
        score = result.get("mean_validation_ce" if joint else "validation_ce")
        status = "endpoint" if score is not None else "no endpoint"
        if group == "interrupted":
            status = "interrupted"
        if score is not None and COLLAPSES.get(path.as_posix()) == round(score, 7):
            status = "collapsed"
        yield {
            "trial": path.as_posix(), "comparison": group, "status": status,
            "channels": config["hidden_size"], "depth": trial["depth"], "seed": trial["seed"],
            "peak_lr": trial["lr"], "residual": trial["residual"], "scale": trial["scale"],
            "attention": attention, "exits": len(config["exit_widths"]),
            "mng": config["membership_normalized_gradients"], "tied": config["tie_word_embeddings"],
            "init_std": config["initializer_range"], "warmup": trial["schedule"]["warmup_steps"],
            "planned_steps": trial["steps"], "val_targets": trial["validation_targets"],
            "val_ce": "" if score is None else f"{score:.7f}",
            "bf16_flash_qk_rel_1": first.get(physical.parent, ""),
            "bf16_flash_qk_rel_2": repeat.get(physical.parent, ""),
            "limitation": limitation,
            "untested": "row initialization, row LR/decay, mu-Elastic, explicit SDPA backend sweep",
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    writer = None
    for row in inventory(args.root):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), delimiter="\t", lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
