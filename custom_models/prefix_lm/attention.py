"""Causal attention for Prefix-LM. Projections and position embeddings stay in the model."""
from typing import NamedTuple

import torch
import torch.nn.functional as F
from packaging.version import Version

_import_error = ""
try:
    from flash_attn import __version__
    if Version(__version__) < Version("2.7.4"):
        raise ImportError(f"found flash-attn {__version__}, need >=2.7.4")
    from flash_attn import flash_attn_func, flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func
except (ImportError, OSError) as exc:
    flash_attn_func = flash_attn_qkvpacked_func = flash_attn_varlen_qkvpacked_func = None
    _import_error = str(exc)


class Segments(NamedTuple):
    offsets: torch.Tensor
    max_length: int


def resolve_backend(backend, device, dtype, head_dim):
    """Resolve once per compiled shape. Never silently substitute a requested Flash kernel."""
    if backend == "sdpa":
        return "sdpa"
    if flash_attn_func is None:
        if backend == "flash_attn":
            raise ImportError(f"Install flash-attn>=2.7.4,<3 for this PyTorch and CUDA build: {_import_error}")
    elif (device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
          and head_dim <= 256 and torch.cuda.get_device_capability(device)[0] >= 8):
        return "flash_attn"
    elif backend == "flash_attn":
        raise ValueError("FlashAttention needs SM80+ CUDA, FP16/BF16 and head_dim <= 256")
    return "sdpa"


def self_attention(qkv, mask, backend):
    """[batch, time, 3, heads, dim] -> [batch, time, heads, dim]."""
    if isinstance(mask, Segments):
        y = flash_attn_varlen_qkvpacked_func(
            qkv.squeeze(0), mask.offsets, mask.max_length,
            causal=True, deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        return y.unsqueeze(0)
    if mask is None and resolve_backend(backend, qkv.device, qkv.dtype, qkv.size(-1)) == "flash_attn":
        return flash_attn_qkvpacked_func(
            qkv, causal=True, deterministic=torch.are_deterministic_algorithms_enabled(),
        )
    return _sdpa(*qkv.unbind(2), mask)


def cached_attention(q, k, v, backend, mask=None):
    """Queries occupy the last T positions of the cache. FlashAttention >=2.1 aligns bottom-right."""
    if mask is None and resolve_backend(backend, q.device, q.dtype, q.size(-1)) == "flash_attn":
        return flash_attn_func(q, k, v, causal=True, deterministic=torch.are_deterministic_algorithms_enabled())
    if mask is None and 1 < q.size(1) < k.size(1):
        pos = torch.arange(k.size(1), device=q.device)
        mask = pos[-q.size(1):, None] >= pos
    return _sdpa(q, k, v, mask)


def _sdpa(q, k, v, mask):
    causal = mask is None and q.size(1) == k.size(1)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, is_causal=causal,
    )
    return y.transpose(1, 2)
