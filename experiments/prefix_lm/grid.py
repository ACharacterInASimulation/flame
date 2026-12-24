"""Print verified 20B validation NLLs for the independent Prefix-LM grid."""
import argparse
import hashlib
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs" / "prefix_lm"
STUDY = json.loads((CONFIGS / "study.json").read_text())
MODEL = json.loads((CONFIGS / STUDY["model"]).read_text())
ROOT = REPO / "exp/prefix_lm/e0_rope/grid48"
CORPUS = "fineweb_edu_50b_gpt2"
E0_MANIFEST = CONFIGS / CORPUS / "dataset_manifest.json"
E0_VALIDATION = "f3f3b35bcf2fca0bfbed2cbb9acb1f01ae570f38e9c90ee92746ac1c3923b46f"
TRAIN_HASH = {
    64: "62bf4f2d0a9dbcce9510a238c1915f76e06bc0141e5fe3bb8c29722aaca94af0",
    9537: "a88845a8d3c79d4a778907e3384987508ae627a2ced794d9bcc4618e02b1005e",
    76294: "97cc44f379e5713e7e5c065f37fd20540c551188c27c3a109c711a642b946caa",
}
SEED = STUDY["seed"]
STEPS = STUDY["budgets"][-1]["steps"]
PEAK = {int(d): lr for d, lr in STUDY["peak_lr"].items()}
DEPTHS = sorted(PEAK)
MICROBATCHES = {int(w): dict(zip(DEPTHS, sizes, strict=True)) for w, sizes in STUDY["microbatches"].items()}


def default_data():
    local = REPO / "datasets" / CORPUS
    shared = REPO.parent / "yoco-flame/datasets" / CORPUS
    return shared if not (local / "dataset_manifest.json").exists() and shared.is_dir() else local


def output_path(root, width, depth):
    name = f"w{width}_d{depth}"
    path = root / name
    # The original four width-64 winners already completed the full schedule.
    if width == 64 and root == ROOT and not path.exists():
        winner = root.parent / "horizon_20b_single" / name / "peak"
        if (winner / "result.json").is_file():
            return winner
    return path


def score(path, width, depth, steps=STEPS):
    """Reject mismatched shapes, optimizer settings, token streams and partial runs."""
    meta = json.loads((path / "trial.json").read_text())
    result = json.loads((path / "result.json").read_text())
    blocks = width // MODEL["width_block_size"]
    lr, micro = PEAK[depth], MICROBATCHES[width][depth]
    wd = STUDY["optimizer"]["weight_decay"]
    expected = dict(
        width=blocks, depth=depth, seed=SEED, e0=True, individual=True, steps=steps,
        lr=lr, row_init_std=MODEL["row_init_std"], residual="add", scale=1.0,
        output_init_scale=1.0, embedding_std=MODEL["initializer_range"], mu_elastic_hidden=True,
        position_embedding_type="rope", rope_theta=MODEL["rope_theta"], cuda_graph=True,
        attention_backend="flash_attn", bf16_reduced_precision_reduction=False, deterministic=True,
        validation_targets=33521664, validation_subset="full", input_tokens=steps * 262144,
        input_layout=[16, 4, 4, 1024], train_hash_scheme="sha256-chain-per-update",
        microbatch_size=micro, gradient_accumulation_steps=256 // micro,
        optimizer={**STUDY["optimizer"], "lr": lr}, schedule=STUDY["lr_scheduler"],
        max_norm=STUDY["max_norm"], adam_groups=[[lr / r, wd * r] for r in range(1, blocks + 1)],
        manifest_sha256=hashlib.sha256(E0_MANIFEST.read_bytes()).hexdigest(), val_sha256=E0_VALIDATION,
    )
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Incompatible {key} in {path}")
    if result["step"] != steps or not math.isfinite(result["validation_ce"]):
        raise ValueError(f"Invalid endpoint in {path}")
    if not result.get("train_sha256") or (steps in TRAIN_HASH and result["train_sha256"] != TRAIN_HASH[steps]):
        raise ValueError(f"Different training tokens or sampling order in {path}")
    return result["validation_ce"]


def table(root):
    yield "| Width | " + " | ".join(f"{d} layers" for d in DEPTHS) + " |"
    yield "|---:|" + "---:|" * len(DEPTHS)
    for width in sorted(MICROBATCHES):
        values = []
        for depth in DEPTHS:
            path = output_path(root, width, depth)
            values.append(f"{score(path, width, depth):.5f}" if (path / "result.json").is_file() else "—")
        yield f"| {width} | " + " | ".join(values) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print("\n".join(table(parser.parse_args().root.resolve())))
