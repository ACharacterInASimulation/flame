"""Analytic forward costs per input token for the 48 independent E0 models."""
import argparse
import csv
import io
from bisect import bisect_left
from pathlib import Path

from experiments.prefix_lm.grid import DEPTHS, MICROBATCHES, MODEL, STUDY

HERE = Path(__file__).resolve().parent
B = MODEL["width_block_size"]
V = MODEL["vocab_size"]
N = STUDY["cost"]["context_tokens"]
WIDTHS = [w // B for w in sorted(MICROBATCHES)]


def cost(k, d, variant="add"):
    """One exit with k width blocks and d layers, including the tied vocabulary projection."""
    if variant != "add" or k not in WIDTHS or d not in DEPTHS:
        raise ValueError("Expected an independent E0 shape")
    h = B * k
    tiles = k * (k + 1) // 2
    matrix_params = 12 * d * B**2 * tiles
    projections = 2 * matrix_params
    attention = 2 * d * N * h
    head = 2 * h * V
    body = projections + attention
    params = matrix_params + (13 * d + 2) * h
    return dict(
        k=k, depth=d, hidden=h, ffn=4 * h, active_nonembedding_params=params, parameters=params + V * h,
        kv_bytes_per_token=2 * d * h * STUDY["cost"]["kv_bytes_per_element"],
        projections_flops=projections, causal_attention_flops=attention,
        body_flops=body, head_flops=head, total_flops=body + head,
        decode_flops=body + head + attention, dense_masked_flops=24 * d * h**2 + attention + head,
    )


def brackets(grid):
    """Bracket each full-depth budget at each shallower depth without extrapolation."""
    for metric in ("body_flops", "total_flops"):
        for k in WIDTHS:
            target = grid[k, max(DEPTHS)][metric]
            for d in DEPTHS[:-1]:
                costs = [grid[w, d][metric] for w in WIDTHS]
                i = bisect_left(costs, target)
                hit = costs[0] <= target <= costs[-1]
                j = i if hit and costs[i] == target else i - 1
                yield dict(
                    metric=metric, reference_k=k, target_flops=target, depth=d,
                    lower_k=WIDTHS[j] if hit else None, upper_k=WIDTHS[i] if hit else None,
                    lower_flops=costs[j] if hit else None, upper_flops=costs[i] if hit else None,
                )


def tsv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "NA" if v is None else v for k, v in row.items()})
    return out.getvalue()


def build():
    expected = dict(residual_mode="add", position_embedding_type="rope", tie_word_embeddings=True,
                    projection_bias=True, lm_head_bias=False, head_dim=B, ffn_block_size=4 * B,
                    projection_layout="block_lower_triangular", num_key_value_heads=max(WIDTHS))
    if any(MODEL[k] != v for k, v in expected.items()) or N > MODEL["max_position_embeddings"]:
        raise ValueError("Review the E0 cost model for this configuration")
    grid = {(k, d): cost(k, d) for k in WIDTHS for d in DEPTHS}
    return {"forward.tsv": tsv(list(grid.values())), "matches.tsv": tsv(list(brackets(grid)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check previously generated local tables")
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
