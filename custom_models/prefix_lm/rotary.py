"""Head-local RoPE. Share position tables across all layers in one forward."""
import torch


@torch.library.custom_op("prefix_lm::rotate", mutates_args=(), device_types="cuda")
def _rotate_cuda(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool) -> torch.Tensor:
    # FLA's dispatch is compiler-disabled. Expose its existing kernel as one
    # opaque operation so fullgraph compilation can keep the surrounding block.
    from fla.modules.rotary.ops import rotary_embedding_fwdbwd

    return rotary_embedding_fwdbwd(x.contiguous(), cos, sin, conjugate=inverse)


@_rotate_cuda.register_fake
def _rotate_fake(x, cos, sin, inverse):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _save_rotation(ctx, inputs, output):
    _, cos, sin, ctx.inverse = inputs
    ctx.save_for_backward(cos, sin)


def _rotate_backward(ctx, grad):
    # The tables are constants. The input Jacobian transpose is the inverse rotation.
    cos, sin = ctx.saved_tensors
    return _rotate_cuda(grad, cos, sin, not ctx.inverse), None, None, None


_rotate_cuda.register_autograd(_rotate_backward, setup_context=_save_rotation)


def rotary_tables(positions, dim, theta, dtype):
    # Explicit positions can differ per example (e.g. left padding). Packed documents
    # already have local positions. Always evaluate phases before the BF16 cast.
    acc = torch.float64 if dtype == torch.float64 else torch.float32
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=acc) / dim)
    phase = positions.unsqueeze(-1).to(acc) * inv
    return phase.cos().to(dtype), phase.sin().to(dtype)


def rotate_qk(qkv, tables):
    """Rotate Q and K in [B,T,3,H,D] before caching. Values never rotate."""
    if tables is None:
        return qkv
    cos, sin = tables
    qk = qkv[:, :, :2].flatten(2, 3)
    if qk.is_cuda and cos.ndim == 2 and qk.dtype != torch.float64 and qk.size(-1) <= 256:
        # Concatenate heads so the two rotations use a single FLA kernel.
        rotated = _rotate_cuda(qk, cos.to(qk.dtype), sin.to(qk.dtype), False)
    else:
        # Per-example positions, CPU and high-precision reference path.
        a, b = qk.to(cos.dtype).chunk(2, dim=-1)
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        rotated = torch.cat((a * c - b * s, b * c + a * s), dim=-1).to(qk.dtype)
    return torch.cat((rotated.unflatten(2, (2, -1)), qkv[:, :, 2:]), dim=2)
