"""Check the proposed study manifests, scaling isolation and paired LR decisions."""

import csv
import math
from pathlib import Path

import pytest
import torch

from custom_models.prefix_lm import PrefixLMConfig, PrefixLMForCausalLM
from custom_models.prefix_lm.layers import TriangularLinear
from experiments.prefix_lm.check_individual_mu import prepare
from experiments.prefix_lm.tune_depth import trial_config
from experiments.prefix_lm.width_tuning import plan


@pytest.mark.parametrize("pilot,file,count", [(False, "width_screen.tsv", 144), (True, "pilot.tsv", 96)])
def test_width_study(pilot, file, count):
    trials = list(plan.screen(pilot=pilot))
    assert len(trials) == len({row["trial"] for row in trials}) == count
    with (Path(plan.__file__).parent / file).open() as handle:
        assert list(csv.DictReader(handle, delimiter="\t")) == [
            {k: str(v) for k, v in row.items()} for row in trials
        ]
    widths = (1, 6, 12) if pilot else range(1, 13)
    for k in widths:
        for rule in plan.RULES if pilot else ("uniform",):
            rows = [t for t in trials if t["heads"] == k and t["scaling"] == rule]
            if pilot and k == 1 and rule == "row_init":
                assert not rows
                continue
            assert {(float(t["base_lr"]), t["seed"]) for t in rows} == {
                (lr, seed) for lr in plan.RATES for seed in plan.SEEDS
            }
            assert all(t["channels"] == 64*k and t["warmup"] < t["pause_at"] < 8583 for t in rows)


def test_paired_search():
    scores = {r: {45: 4.0, 46: 4.0} for r in plan.RATES}
    scores[0.0024] = {45: 3., 46: 3.}
    scores[0.0037] = {45: 2., 46: None}
    assert plan.rank(scores)[0] == 0.0024
    assert 0.0037 not in plan.rank(scores)
    action, proposals = plan.refine(scores)
    assert action == "refine"
    assert proposals == pytest.approx([math.sqrt(0.0024 * x) for x in (0.0012, 0.0037)])
    with pytest.raises(ValueError, match="seed"):
        plan.rank({0.0024: {45: 3.}})
    with pytest.raises(ValueError, match="Invalid CE"):
        plan.rank({0.0024: {45: 3., 46: math.nan}})
    with pytest.raises(ValueError, match="No candidate"):
        plan.rank({0.0024: {45: 3., 46: None}})
    with pytest.raises(ValueError, match="coarse grid"):
        plan.refine({0.0024: {45: 3., 46: 3.}})


@pytest.mark.parametrize("best,extra", [(0.0003, 0.00015), (0.0048, 0.0096)])
def test_edge_expansion(best, extra):
    scores = {r: {s: (2. if r == best else 3.) for s in plan.SEEDS} for r in plan.RATES}
    assert plan.refine(scores) == ("expand", (extra,))
    scores[extra] = dict.fromkeys(plan.SEEDS, 1.)
    assert plan.refine(scores) == ("unbracketed", ())


@pytest.mark.parametrize("in_block,out_block", [(64, 192), (64, 64), (64, 256), (256, 64)])
def test_probe_row_initializations(in_block, out_block):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 3 * in_block)
    outputs = {}
    for rule in plan.RULES:
        torch.manual_seed(4)
        module = TriangularLinear(3, in_block, out_block)
        prepare(module, rule)
        outputs[rule] = module(x).unflatten(-1, (3, out_block))
    scale = torch.arange(1, 4).sqrt().view(3, 1)
    torch.testing.assert_close(outputs["row_init"], outputs["uniform"] / scale)
    torch.testing.assert_close(outputs["hidden"], outputs["row_init"] / math.sqrt(in_block / 64))
    torch.testing.assert_close(outputs["row_init"][..., 0, :], outputs["uniform"][..., 0, :], rtol=0, atol=0)


@pytest.mark.parametrize("std", [0.01, 0.02, 0.04])
def test_row_initialization_changes_only_hidden_weights(std):
    def make(scale):
        torch.manual_seed(42)
        cfg = trial_config(3, 3, "add", row_init_std=scale)
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id = 127, 1, 2
        return PrefixLMForCausalLM(cfg)

    baseline, variant = make(None), make(std)
    assert variant.lm_head.weight is variant.model.embeddings.weight
    assert variant.config.row_init_std == std
    for (name, w), (other, v) in zip(baseline.named_parameters(), variant.named_parameters(), strict=True):
        assert name == other
        if isinstance(baseline.get_submodule(name.rsplit(".", 1)[0]), TriangularLinear) and name.endswith(".weight"):
            for r, (old, new) in enumerate(zip(w.split((1, 2, 3)), v.split((1, 2, 3))), 1):
                torch.testing.assert_close(new, old * (std / 0.02) * r**-0.5, atol=1e-8, rtol=1e-6)
        else:
            torch.testing.assert_close(w, v, atol=0, rtol=0)
    with pytest.raises(ValueError, match="row_init_std"):
        PrefixLMConfig(row_init_std=0)
