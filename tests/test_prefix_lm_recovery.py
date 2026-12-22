"""The one-head extension needs a healthy fork as well as a good cooled score."""
import pytest

from experiments.prefix_lm.check_width64_recovery import stability


def log(bad_at=None, norm=1.0, ce=5.0):
    return "\n".join(
        f"step={step} lr=0.0037 train_ce={ce} grad_norm={norm if step == bad_at else 1.0} elapsed=100.0"
        for step in sorted({*range(8064, 9537, 32), 8583, 9537})
    )


def test_healthy_fork_and_cooled_endpoint():
    assert stability(log(), 5.02, 8583, 9537)["8583"]["median_grad_norm"] == 1


@pytest.mark.parametrize("step", [8576, 8583, 9537])
def test_reject_bad_checkpoint_with_finite_loss(step):
    with pytest.raises(ValueError, match="Unstable"):
        stability(log(step, 360.0), 5.02, 8583, 9537)


def test_reject_missing_results_or_failed_validation():
    with pytest.raises(ValueError, match="Missing"):
        stability(log().replace("step=8583", "step=8582"), 5.02, 8583, 9537)
    with pytest.raises(ValueError, match="validation"):
        stability(log(), 9.15, 8583, 9537)
    with pytest.raises(ValueError, match="Nonfinite"):
        stability(log(8583, float("nan")), 5.02, 8583, 9537)
