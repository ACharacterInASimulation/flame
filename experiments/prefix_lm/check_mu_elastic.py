"""CPU feasibility check for μ-Elastic on packed Prefix-LM projections and a split output head."""
import math

import torch
import torch.nn.functional as F

from custom_models.prefix_lm.layers import TriangularLinear
from custom_models.prefix_lm.readout import cumulative_logits

# A 64-channel proxy makes q equal to the one-based output block index.
WIDTHS = tuple(range(1, 13))
G = 64
DTYPE = torch.float64


def error(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    return (actual.detach() - expected.detach()).abs().max().item()


def check_projection(in_block, out_block):
    """Compare AdamW on storage-sharing rows with the explicit update on the packed tensor."""
    layer = TriangularLinear(len(WIDTHS), in_block, out_block, bias=False, fuse=False).to(DTYPE)
    expansion = in_block // G  # Four for FFN down, one for the other three projections.
    lr, wd, eps = 0.002, 0.1, 1e-8
    b1, b2 = 0.9, 0.95
    rows = layer.weight.detach().split(WIDTHS)
    groups = []
    for r, row in zip(WIDTHS, rows, strict=True):
        std = 0.02 * math.sqrt(expansion / r)
        torch.nn.init.trunc_normal_(row, std=std, a=-3 * std, b=3 * std)
        groups.append({"params": [row], "lr": lr / r, "weight_decay": wd * r})
    opt = torch.optim.AdamW(groups, betas=(b1, b2), eps=eps, foreach=False)

    expected = layer.weight.detach().clone()
    m, v = torch.zeros_like(expected), torch.zeros_like(expected)
    indices = torch.tensor(WIDTHS)
    q = indices.repeat_interleave(indices)[:, None].to(DTYPE)
    update_error = 0.0
    for step in range(1, 5):
        layer.zero_grad(set_to_none=True)
        x = torch.randn(8, len(rows) * in_block, dtype=DTYPE)
        y = layer(x) / expansion
        (y * torch.randn_like(y)).sum().backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0, error_if_nonfinite=True)
        grad = layer.weight.grad
        # The model owns the gradient. Refresh the optimizer's views after each backward.
        for row, part in zip(rows, grad.split(WIDTHS), strict=True):
            row.grad = part
        opt.step()

        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad.square()
        update = (m / (1 - b1**step)) / ((v / (1 - b2**step)).sqrt() + eps)
        expected = (1 - lr * wd) * expected - (lr / q) * update
        update_error = max(update_error, error(layer.weight, expected))

    with torch.no_grad():
        full = layer(x) / expansion
        prefix_error = max(error(layer(x[:, :r * in_block]) / expansion, full[:, :r * out_block]) for r in WIDTHS)
    return update_error, prefix_error


def check_readout():
    """Check Eq. 23 at every width, including gradients through both cumulative sums."""
    dim = G * len(WIDTHS)
    hidden = torch.randn(2, 5, dim, dtype=DTYPE, requires_grad=True)
    initial = torch.randn(37, dim, dtype=DTYPE) * 0.02
    delta = torch.randn_like(initial).mul_(0.01).requires_grad_()
    alpha = torch.linspace(0.5, 1.5, len(WIDTHS), dtype=DTYPE, requires_grad=True)
    fixed = cumulative_logits(hidden, initial, WIDTHS)
    learned = cumulative_logits(hidden, delta, WIDTHS)
    cumulative, direct = [], []
    for s in WIDTHS:
        n = s * G
        cumulative.append(alpha[s - 1] * (fixed[s] / math.sqrt(s) + learned[s] / s))
        weight = initial[:, :n] / math.sqrt(s) + delta[:, :n] / s
        direct.append(alpha[s - 1] * F.linear(hidden[..., :n], weight))
    actual, expected = torch.stack(cumulative), torch.stack(direct)
    probe = torch.randn_like(actual)
    inputs = (hidden, delta, alpha)
    grads = torch.autograd.grad(actual, inputs, probe)
    reference = torch.autograd.grad(expected, inputs, probe)
    return error(actual, expected), max(error(a, b) for a, b in zip(grads, reference, strict=True))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    for name, shape in (("qkv", (G, 3 * G)), ("out", (G, G)), ("up", (G, 4 * G)), ("down", (4 * G, G))):
        update, prefix = check_projection(*shape)
        print(f"{name} max |error|    update {update:.3g}    prefix {prefix:.3g}")
    logits, gradient = check_readout()
    print(f"split head max |error|    logits {logits:.3g}    gradient {gradient:.3g}")
