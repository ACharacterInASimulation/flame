"""Check the same-LR, FP32-attention replacement for the failed one-head, three-layer run."""
import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from experiments.prefix_lm import plan_individual as plan
from experiments.prefix_lm.run_individual import verify


def stability(log, validation_ce, fork, end):
    """Inspect both the state used for extension and the separately cooled endpoint."""
    samples = {}
    for line in log.splitlines():
        if line.startswith("step="):
            fields = dict(field.split("=", 1) for field in line.split())
            samples[int(fields["step"])] = (float(fields["train_ce"]), float(fields["grad_norm"]))
    if not math.isfinite(validation_ce) or not 0 < validation_ce < 5.5:
        raise ValueError(f"Width-64 validation CE {validation_ce} outside recovery range")
    report = {"validation_ce": validation_ce}
    for step in (fork, end):
        # The trainer prints every 32 steps, plus the exact fork and endpoint.
        previous = (step - 1) // 32 * 32
        steps = [step, *(previous - 32 * offset for offset in range(7))]
        if any(s not in samples for s in steps):
            raise ValueError(f"Missing samples at or before step {step}")
        losses, norms = zip(*(samples[s] for s in steps), strict=True)
        if not all(map(math.isfinite, (*losses, *norms))):
            raise ValueError(f"Nonfinite metrics around step {step}")
        ce, norm = statistics.median(losses), statistics.median(norms)
        if ce >= 5.5 or norm >= 5.0 or max(norms) >= 100.0:
            raise ValueError(f"Unstable around step {step}, median CE {ce}, median/max norm {norm}/{max(norms)}")
        report[str(step)] = {"median_train_ce": ce, "median_grad_norm": norm, "peak_grad_norm": max(norms)}
    return report


def check(grid, candidate, name):
    refs = json.loads((grid / "reference.json").read_text())
    row = plan.trial("narrow", 1, 3, refs["residual"], refs["lr"])
    budget = plan.costs.STUDY["budgets"][0 if name == "2.5B" else 1]
    directory = candidate / name
    verify(directory, row, budget, refs[name])
    trial = json.loads((directory / "trial.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    original = json.loads((grid / row["run_id"] / "2.5B/trial.json").read_text())
    if trial["init_sha256"] != original["init_sha256"] or trial["adam_eps"] != original["adam_eps"]:
        raise ValueError("Initialization or Adam epsilon differs from the original run")
    if trial.get("fp32_attention") is not True or config.get("fp32_attention") is not True:
        raise ValueError("Expected FP32 attention in both trial and model")
    parent = str(candidate / "2.5B") if name == "5B" else None
    if trial["parent"] != parent:
        raise ValueError("Unexpected training parent")
    result = json.loads((directory / "result.json").read_text())
    scores = np.load(directory / "val_ce.npy", allow_pickle=False)
    if scores.shape != (8192,) or not np.isfinite(scores).all() or float(scores.mean()) != result["validation_ce"]:
        raise ValueError("Full validation scores do not match result")
    return stability((candidate / f"{name}.log").read_text(), result["validation_ce"],
                     budget["fork_after_step"], budget["steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("budget", choices=("2.5B", "5B"))
    args = parser.parse_args()
    print(json.dumps(check(args.grid, args.candidate.resolve(), args.budget), indent=2))
