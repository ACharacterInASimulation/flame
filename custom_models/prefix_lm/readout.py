"""Shared cumulative classifier and bounded-memory, first-order training objective."""
from bisect import bisect_left
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .layers import accumulation_dtype

# Bound the private fast-path logits to 512 MiB in BF16.
_MAX_SINGLE_EXIT_ELEMENTS = 2**28


def _blocks(x, k):
    return x.reshape(-1, k, x.size(-1) // k).transpose(0, 1)


def single_exit_loss(state, weight, targets, fuse=True, chunk_tokens=512, *, fused_ce_tokens=0):
    """One tied projection. Targets are already shifted, with the last position omitted."""
    h = state.size(-1)
    w = weight[:, :h]
    padding = -w.size(0) % 64
    tokens = state.numel() // h
    use_fla = fuse and state.is_cuda and state.dtype != torch.float64 and find_spec("fla") is not None
    # A profiled microbatch may opt into one larger, in-place BF16 FLA buffer.
    # Keep the tiled fallback for other dtypes, larger inputs and unprofiled callers.
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else state.dtype
    profiled = use_fla and dtype == torch.bfloat16 and tokens <= fused_ce_tokens
    if not profiled and tokens * (w.size(0) + padding) > _MAX_SINGLE_EXIT_ELEMENTS:
        # A single exit can treat the entire active width as one projection block.
        hidden = state[:, :-1].unsqueeze(0)
        return _PrefixLoss.apply(hidden, weight, targets, [1], [1], "cross_entropy", chunk_tokens, fuse, "bmm")
    if use_fla:
        from fla.modules.fused_cross_entropy import FusedCrossEntropyLoss

        # Keep both GEMM axes aligned. The last position of every sequence has
        # no next-token target. The extra vocabulary columns have zero mass.
        if padding:
            w = F.pad(w.to(dtype), (0, 0, 0, padding))
        logits = F.linear(state.reshape(-1, h), w)
        if padding:
            # FLA consumes this private buffer in place, and the padded rows
            # have no parameters. Avoid a CopySlices node for the full matrix.
            with torch.no_grad():
                logits[:, -padding:] = -torch.inf
        labels = F.pad(targets, (0, 1), value=-100).flatten()
        loss = FusedCrossEntropyLoss(reduction="sum", inplace_backward=True)(logits, labels)
    else:
        logits = F.linear(state[:, :-1].reshape(-1, h), w)
        loss = F.cross_entropy(logits.to(accumulation_dtype(state)), targets.flatten(), reduction="sum")
    return loss / targets.ne(-100).sum().clamp_min(1)


def cumulative_logits(hidden, weight, widths):
    """Explicit Eq. 4 logits for evaluation. Training uses the tiled implementation below."""
    k = widths[-1]
    parts = torch.bmm(_blocks(hidden, k), _blocks(weight[:, :hidden.size(-1)], k).transpose(1, 2))
    logits = parts.cumsum(0, dtype=accumulation_dtype(parts))
    return {w: logits[w - 1].view(*hidden.shape[:-1], -1) for w in widths}


def _torch_chunk(parts, labels, scale, hsd, chosen, owners, acc, need_grad):
    logits = parts.cumsum(0, dtype=acc)
    if chosen is not None:
        logits = logits.index_select(0, chosen)
    logp = logits.log_softmax(-1)
    del logits
    p = logp.exp()
    index = labels.view(1, -1, 1).expand(p.size(0), -1, 1)
    ce = -logp.gather(2, index).squeeze(2)
    if hsd:
        losses = ce[-1] + (p[1:] * (logp[1:] - logp[:-1])).sum((0, 2))
    else:
        losses = ce.sum(0)
    del logp
    if need_grad:
        p.scatter_add_(2, index, -torch.ones_like(index, dtype=p.dtype))
        p.mul_(scale[None, :, None])
        if not hsd and p.size(0) > 1:
            p = p.flip(0).cumsum(0).flip(0)
        if owners is not None:
            p = p.index_select(0, owners)
    return (losses * scale).sum(), p.to(parts.dtype) if need_grad else None


def _bmm_chunk(x, w, labels, scale, dw, hsd, chosen, owners, vocab, fused):
    """Original tiled classifier for HSD, sparse exit lists and reference runs."""
    parts = torch.bmm(x, w.transpose(1, 2))
    if fused:
        from .fused_readout import fused_chunk

        loss, grad = fused_chunk(parts, labels, scale, hsd, vocab)
    else:
        loss, grad = _torch_chunk(parts, labels, scale, hsd, chosen, owners, scale.dtype, dw is not None)
    if dw is None:
        return loss, None
    dx = torch.bmm(grad, w).transpose(0, 1).flatten(1)
    dw.add_(torch.bmm(grad.transpose(1, 2), x))
    return loss, dx


class _PrefixLoss(torch.autograd.Function):
    """Accumulate the exact scalar and its first derivatives a token tile at a time.

    For Eq. 6 the gradient for projection block i is (p_i - one_hot(y)) / K by
    telescoping the detached adjacent teachers (Appendix A.1). The label-only
    objective instead needs the reverse cumulative sum of logit gradients.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, widths, depths, objective, chunk_tokens, fuse, backend):
        # hidden: [exits, batch, tokens, channels], targets already shifted once.
        k, h = widths[-1], hidden.size(-1)
        device = hidden.device
        compute = hidden.dtype
        if torch.is_autocast_enabled(device.type):
            compute = torch.get_autocast_dtype(device.type)
        acc = accumulation_dtype(hidden)
        vocab = weight.size(0)
        padding = -vocab % 64
        targets = targets.flatten()
        valid = targets.ne(-100)
        count = valid.sum().clamp_min(1).to(acc)
        labels = targets.masked_fill(~valid, 0)
        total = hidden.new_zeros((), dtype=acc)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        chosen = owners = None
        # Both Triton implementations process consecutive widths starting at one.
        cuda = (fuse and device.type == "cuda" and compute == torch.bfloat16 and len(widths) == k
                and 4096 <= vocab <= 262144 and find_spec("triton") is not None)
        stream = (cuda and backend != "bmm" and objective == "cross_entropy"
                  and acc == torch.float32 and h == 64 * k and 2 <= k <= 16)
        fused_bmm = cuda and not stream and need_grad and k * chunk_tokens * (vocab + padding) < 2**31
        if stream:
            from .fused_classifier import streaming_ce

            # Keep all kernel offsets in int32 even for unusually large batches.
            chunk_tokens = min(chunk_tokens, 4096)
            parallel = backend == "parallel" and k % 2 == 0
            w = weight[:, :h].to(compute)
        else:
            w = _blocks(weight[:, :h], k).to(compute)
            # Aligned BMM output strides enable Tensor Cores with GPT-2's odd
            # vocabulary size. Padded columns are excluded from every reduction.
            if fused_bmm and padding:
                w = torch.nn.functional.pad(w, (0, 0, 0, padding))
        w = w.contiguous()
        dw = None
        if need_grad:
            dh = torch.empty_like(hidden, memory_format=torch.contiguous_format)
            dw = torch.zeros_like(w, dtype=acc)
        if len(widths) != k:
            chosen = torch.tensor([i - 1 for i in widths], device=device)
            owners = torch.tensor([bisect_left(widths, i) for i in range(1, k + 1)], device=device)

        for d, depth in enumerate(depths):
            scale = (depth / (sum(depths) * len(widths))) / count
            features = hidden[d].reshape(-1, h)
            for start in range(0, targets.numel(), chunk_tokens):
                sl = slice(start, start + chunk_tokens)
                scales = valid[sl] * scale
                if stream:
                    x = features[sl].to(compute)
                    loss, dx = streaming_ce(x, w, labels[sl], scales, dw, parallel)
                else:
                    x = _blocks(features[sl], k).to(compute)
                    loss, dx = _bmm_chunk(x, w, labels[sl], scales, dw, objective == "hsd", chosen, owners, vocab, fused_bmm)
                total.add_(loss)
                if need_grad:
                    dh[d].view(-1, h)[sl] = dx
                del dx
        if need_grad:
            if not stream:
                dw = dw[:, :vocab].transpose(0, 1).reshape(-1, h)
            grad_weight = dw.to(weight.dtype)
            if h < weight.size(1):
                grad_weight = torch.nn.functional.pad(grad_weight, (0, weight.size(1) - h))
            ctx.save_for_backward(dh, grad_weight)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dh, dw = ctx.saved_tensors
        return dh * grad_output, dw * grad_output, None, None, None, None, None, None, None


def prefix_loss(states, weight, targets, widths, depths, objective, chunk_tokens, fuse=True, backend="auto",
                *, fused_ce_tokens=0):
    # A singleton has no distillation teacher and no intermediate width losses.
    if len(widths) == len(depths) == 1:
        return single_exit_loss(states[0], weight, targets, fuse, chunk_tokens, fused_ce_tokens=fused_ce_tokens)
    hidden = torch.stack([state[:, :-1] for state in states])
    if not torch.is_grad_enabled():
        weight = weight.detach()
    return _PrefixLoss.apply(hidden, weight, targets, widths, depths, objective, chunk_tokens, fuse, backend)
