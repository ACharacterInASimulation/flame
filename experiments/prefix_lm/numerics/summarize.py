"""Pool absolute Q/K errors before dividing, using check_attention_precision --compare-backends output."""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["step"], row["backend"]].append(row)
    for (name, step, backend), group in groups.items():
        ref = math.hypot(*(float(row["qk_norm"]) for row in group))
        err = math.hypot(*(float(row["qk_abs"]) for row in group))
        peak = max(group, key=lambda row: float(row["qk_abs"]))
        rms = max(float(row[key]) for row in group for key in ("q_rms", "k_rms"))
        keys = {(int(row["layer"]), int(row["head"])) for row in group}
        if len(group) != len(keys) or len(keys) != max(i for i, _ in keys) * max(j for _, j in keys):
            raise ValueError(f"Missing or duplicate head for {name}, step {step}, {backend}")
        yield (name, step, backend, len(group), rms, ref, err, err / max(ref, 1e-30),
               peak["layer"], peak["head"], peak["qk_abs"])


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as f:
        rows = csv.DictReader(f, delimiter="\t")
        print("model\tstep\tbackend\theads\tmax_q_or_k_rms\tqk_norm\tqk_abs\tqk_rel"
              "\tpeak_abs_layer\tpeak_abs_head\tpeak_qk_abs")
        for summary in summarize(rows):
            print(*(f"{x:.7g}" if isinstance(x, float) else x for x in summary), sep="\t")
