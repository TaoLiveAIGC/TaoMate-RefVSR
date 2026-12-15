"""Single-device inference with CPU-backed transformer blocks."""
from functools import partial
from itertools import chain

import torch
from torch import nn


def bind_weight(owner, leaf, destination, value):
    """Keep meta block parameters backed by CPU safetensors wherever possible."""
    if destination.is_meta:
        # These are inference-only per-block parameters. The original CPU
        # tensor keeps its mapping alive after the shard handle closes.
        value = value.to(dtype=destination.dtype)
        if isinstance(destination, nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(owner, leaf, value)
    else:
        destination.copy_(value)


def _call_on_device(block, hidden, **kwargs):
    # Include non-persistent buffers (notably LoRA A/B) as well as weights.
    # Copies and computation share the current stream. Reuse of GPU storage
    # by the next block is ordered without copying any weights back to CPU.
    tensors = chain(block.named_parameters(), block.named_buffers())
    state = {k: t.to(hidden.device, non_blocking=True) for k, t in tensors}
    if getattr(block, "grouped_qkv", False):
        # H3 stores [head, QKV, dim, in]. The LoRA delta is already in QKV
        # order, so transpose only the base projection, on the compute device.
        key = "attn.qkv_proj.base.weight" if "attn.qkv_proj.base.weight" in state else "attn.qkv_proj.weight"
        weight = state[key]
        state[key] = weight.view(block.attn.num_heads, 3, -1).transpose(0, 1).reshape_as(weight)
        del weight
    return torch.func.functional_call(block, state, (hidden,), kwargs, strict=True)


def active_blocks(blocks, stream_blocks):
    if stream_blocks:
        return (partial(_call_on_device, block) for block in blocks)
    return blocks
