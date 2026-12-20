"""Analytic Prefix-LM budgets. No model, GPU, training run or data download is needed."""

import argparse
import csv
import io
import json
from bisect import bisect_left
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1] / "configs" / "prefix_lm"
STUDY = json.loads((CONFIGS / "study.json").read_text())
MODEL = json.loads((CONFIGS / STUDY["model"]).read_text())
WIDTHS, DEPTHS = MODEL["exit_widths"], MODEL["exit_depths"]
B = MODEL["width_block_size"]
V = MODEL["vocab_size"]
N = STUDY["cost"]["context_tokens"]
RESIDUALS = STUDY["residuals"]


def residual_cost(k, d, group, exits):
    """Count sublayer reads and separate read-only exit queries, including partial groups."""
    h = k * B
    if group is None:
        return 0, 0, 0, 0, 0
    # m completed sublayers. The first sublayer consumes the embedding directly.
    after = [*range(1, 2 * d), *(2 * e for e in exits)]
    sources = [1 + (m + group - 1) // group for m in after]
    pairs = sum(sources)
    # Score dot products and weighted values, each using 2*h FLOPs per source.
    mac_flops = 4 * h * pairs
    # Optional scalar sensitivity with uncached prefix RMS, scans and softmax.
    normalize = pairs * (2 * h + 2 * (k - 1) + 4 * k)
    softmax = k * (4 * pairs - len(after))
    groups = max(sources) - 1
    # Replace 2*d residual adds with 2*d - groups partial-sum adds.
    scalar_delta = normalize + softmax - groups * h
    return pairs, mac_flops, scalar_delta, 2 * d * h, max(sources) * h


def cost(k, d, variant, exits=None):
    """A fixed exit, or a shared backbone with one cumulative head per exit depth."""
    exits = (d,) if exits is None else exits
    h = B * k
    tiles = k * (k + 1) // 2
    matrix_params = 12 * d * B**2 * tiles
    projections = 2 * matrix_params
    attention = 2 * d * N * h
    head = 2 * h * V * len(exits)
    group = RESIDUALS[variant]["attnres_group_sublayers"]
    pairs, extra, scalar, queries, state = residual_cost(k, d, group, exits)
    body = projections + attention + extra
    total = body + head
    return dict(
        residual=variant,
        k=k,
        depth=d,
        hidden=h,
        ffn=4 * h,
        active_nonembedding_params=matrix_params + (13 * d + 2) * h + queries,
        query_params=queries,
        kv_bytes_per_token=2 * d * h * STUDY["cost"]["kv_bytes_per_element"],
        peak_source_elements=state,
        projections_flops=projections,
        causal_attention_flops=attention,
        source_visits=pairs,
        attnres_score_flops=extra // 2,
        attnres_mix_flops=extra // 2,
        attnres_flops=extra,
        body_flops=body,
        head_flops=head,
        total_flops=total,
        attnres_net_ops=extra + scalar,
        decode_flops=total + attention,
        dense_masked_flops=total - projections + 24 * d * h**2,
    )


def shared_passes():
    for name, arm in STUDY["arms"].items():
        if "each" in arm.values():
            continue
        exits = DEPTHS if arm["depths"] == "all" else DEPTHS[-1:]
        widths = WIDTHS if arm["widths"] == "all" else WIDTHS[-1:]
        for variant in RESIDUALS:
            row = cost(max(widths), max(exits), variant, exits)
            yield dict(
                arm=name,
                residual=variant,
                losses=len(widths) * len(exits),
                heads=len(exits),
                source_visits=row["source_visits"],
                attnres_flops=row["attnres_flops"],
                body_flops=row["body_flops"],
                head_flops=row["head_flops"],
                forward_flops=row["total_flops"],
                approx_train_flops=3 * row["total_flops"],
            )


def brackets(grid):
    """Find the same-depth pair of widths bracketing each reference budget."""
    for variant in RESIDUALS:
        for metric in ("body_flops", "total_flops"):
            for k in WIDTHS:
                target = grid[variant, k, max(DEPTHS)][metric]
                for d in DEPTHS[:-1]:
                    costs = [grid[variant, w, d][metric] for w in WIDTHS]
                    i = bisect_left(costs, target)
                    hit = costs[0] <= target <= costs[-1]
                    j = i if hit and costs[i] == target else i - 1
                    yield dict(
                        residual=variant,
                        metric=metric,
                        reference_k=k,
                        target_flops=target,
                        depth=d,
                        lower_k=WIDTHS[j] if hit else None,
                        upper_k=WIDTHS[i] if hit else None,
                        lower_flops=costs[j] if hit else None,
                        upper_flops=costs[i] if hit else None,
                    )


def tsv(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: "NA" if value is None else value for key, value in row.items()} for row in rows)
    return output.getvalue()


def markdown(grid, passes, matches):
    lines = [
        "# GPT-2 exit costs",
        "",
        f"Analytic **MFLOPs per input token** at context {N:,}, vocabulary {V:,}. "
        "One multiply-add counts as two FLOPs. Each total includes the vocabulary head.",
        "The Δ columns count depth scores and value mixing relative to additive residuals. "
        "The [counting guide](../FLOPS.md) covers scalar costs, causal attention and cached decode.",
        "",
        "See [all fixed exits](forward.tsv), [equal-cost brackets](matches.tsv) and "
        "[shared passes](shared_pass.tsv) for unrounded values. Generated by [costs.py](../costs.py).",
    ]
    for d in DEPTHS:
        lines.extend(
            [
                "",
                f"## {d} layers",
                "",
                "| k | Width | Add body | Head | Add total | Full Δ | Full total | Block6 Δ | Block6 total | KV KiB/token |",
                "|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
            ]
        )
        for k in WIDTHS:
            add, full, block = (grid[v, k, d] for v in ("add", "full", "block6"))
            values = [
                add["body_flops"],
                add["head_flops"],
                add["total_flops"],
                full["attnres_flops"],
                full["total_flops"],
                block["attnres_flops"],
                block["total_flops"],
            ]
            amounts = " | ".join(f"{x / 1e6:.4f}" for x in values)
            lines.append(f"| {k} | {k * B} | {amounts} | {add['kv_bytes_per_token'] / 1024:g} |")
    lines.extend(
        [
            "",
            "## Which full-depth widths have a shallower match?",
            "",
            "Cells give the range of full-depth k with an in-grid bracket. "
            "Interpolation applies to losses only. Actual deployment uses discrete exits.",
            "",
            "| Residual | Cost | " + " | ".join(f"d = {d}" for d in DEPTHS[:-1]) + " |",
            "|:--|:--|" + "--:|" * (len(DEPTHS) - 1),
        ]
    )
    for variant in RESIDUALS:
        for metric in ("body_flops", "total_flops"):
            spans = []
            for d in DEPTHS[:-1]:
                widths = [
                    m["reference_k"]
                    for m in matches
                    if m["residual"] == variant
                    and m["metric"] == metric
                    and m["depth"] == d
                    and m["lower_k"] is not None
                ]
                spans.append(f"{min(widths)}–{max(widths)}" if widths else "—")
            lines.append(f"| {variant} | {metric.split('_')[0]} | " + " | ".join(spans) + " |")
    lines.extend(
        [
            "",
            "## Shared training pass",
            "",
            "One full backbone, one cumulative vocabulary projection per supervised depth. "
            "The training estimate uses 3× forward matrix FLOPs. It excludes CE, scans and recomputation.",
            "",
            "| Arm | Residual | Losses | Heads | AttnRes | Body incl. AttnRes | Head work | Forward | Approx. train |",
            "|:--|:--|--:|--:|--:|--:|--:|--:|--:|",
        ]
    )
    for row in passes:
        amounts = " | ".join(
            f"{row[key] / 1e6:.4f}"
            for key in ("attnres_flops", "body_flops", "head_flops", "forward_flops", "approx_train_flops")
        )
        lines.append(f"| {row['arm']} | {row['residual']} | {row['losses']} | {row['heads']} | {amounts} |")
    return "\n".join(lines) + "\n"


def validate():
    """Guard the assumptions in the projection, bias, KV and query counts."""
    h = MODEL["hidden_size"]
    expected = {
        "exit_widths": list(range(1, MODEL["num_attention_heads"] + 1)),
        "num_key_value_heads": len(WIDTHS),
        "hidden_size": B * len(WIDTHS),
        "head_dim": B,
        "attnres_query_block_size": B,
        "attnres_shared_exit_query": True,
        "intermediate_size": 4 * h,
        "ffn_block_size": 4 * B,
        "hidden_act": "gelu_new",
        "projection_bias": True,
        "lm_head_bias": False,
        "tie_word_embeddings": True,
        "norm_type": "hierarchical_layernorm",
        "attnres_scoring": "prefix_rms",
        "projection_layout": "block_lower_triangular",
    }
    for key, value in expected.items():
        if MODEL[key] != value:
            raise ValueError(f"{key} must be {value} for the cost model in FLOPS.md")
    if not DEPTHS or DEPTHS != sorted(set(DEPTHS)) or DEPTHS[0] < 1 or DEPTHS[-1] != MODEL["num_hidden_layers"]:
        raise ValueError("Expected increasing exit depths ending at full depth")
    if not 0 < N <= MODEL["max_position_embeddings"]:
        raise ValueError("Context exceeds the learned position table or is empty")
    modes = {v: (cfg["residual_mode"], cfg["attnres_group_sublayers"]) for v, cfg in RESIDUALS.items()}
    if modes != {"add": ("add", None), "full": ("attnres", 1), "block6": ("attnres", 6)}:
        raise ValueError("Review the residual counts and table headings for these variants")


def build():
    validate()
    grid = {(v, k, d): cost(k, d, v) for d in DEPTHS for k in WIDTHS for v in RESIDUALS}
    passes, matches = list(shared_passes()), list(brackets(grid))
    return {
        "forward.tsv": tsv(list(grid.values())),
        "matches.tsv": tsv(matches),
        "shared_pass.tsv": tsv(passes),
        "README.md": markdown(grid, passes, matches),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the checked-in tables are stale.")
    args = parser.parse_args()
    directory = HERE / "tables"
    for name, content in build().items():
        path = directory / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"Regenerate {path} using {Path(__file__).name}")
        else:
            directory.mkdir(exist_ok=True)
            path.write_text(content)
        print(f"{'Checked' if args.check else 'Wrote'} {path.name}")
