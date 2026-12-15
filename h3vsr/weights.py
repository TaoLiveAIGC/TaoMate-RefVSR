"""Load a paired raw generator LoRA and spatial upsampler inference export."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from digitalhuman_h3.distributed import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    tp_all_reduce,
)


def generator_targets():
    blocks = [f'token_refiner.blocks.{i}' for i in range(2)] + [f'blocks.{i}' for i in range(50)]
    return [f'{block}.{proj}' for block in blocks for proj in ('attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2')]


class _InferenceLoRA(nn.Module):
    """Add the native per-shard low-rank update after the base projection."""

    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.row_parallel = isinstance(base, RowParallelLinear)
        if self.row_parallel:
            a = a.chunk(base.tp_size, dim=1)[base.tp_rank]
        elif isinstance(base, MergedColumnParallelLinear):
            groups = b.split(base.output_sizes, dim=0)
            b = torch.cat([group.chunk(base.tp_size, dim=0)[base.tp_rank] for group in groups])
        elif isinstance(base, ColumnParallelLinear):
            b = b.chunk(base.tp_size, dim=0)[base.tp_rank]
        else:
            raise TypeError(f'Unsupported H3 projection {type(base).__name__}')
        if a.shape[1] != base.weight.shape[1] or b.shape[0] != base.weight.shape[0]:
            raise ValueError('LoRA and local H3 projection dimensions differ')
        self.register_buffer('lora_a', a.contiguous().to(base.weight), persistent=False)
        self.register_buffer('lora_b', b.contiguous().to(base.weight), persistent=False)

    def forward(self, inputs):
        base_output = self.base(inputs)
        delta = F.linear(F.linear(inputs.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        if self.row_parallel and self.base.tp_size > 1:
            delta = tp_all_reduce(delta, context=self.base.parallel_context)
        # The released adapters use alpha=rank=128.
        # Both projections already return fresh tensors. Reuse one in inference
        # to avoid a third full-sequence allocation (especially the MLP gate).
        if torch.is_inference_mode_enabled():
            return base_output.add_(delta)
        return base_output + delta


@dataclass
class InferenceWeights:
    generator_state: dict
    upscaler_state: dict
    metadata: dict

    def apply_generator(self, transformer):
        """Attach the raw adapter to the 208 projections of a loaded native DiT."""
        for name in generator_targets():
            parent_name, leaf = name.rsplit('.', 1)
            parent = transformer.get_submodule(parent_name)
            projection = getattr(parent, leaf)
            a = self.generator_state[name + '.lora_a']
            b = self.generator_state[name + '.lora_b']
            setattr(parent, leaf, _InferenceLoRA(projection, a, b).eval())
        return transformer


def load_weights(checkpoint):
    """Read the public adapter and matching upsampler on CPU."""
    path = Path(checkpoint).expanduser()
    metadata = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    generator, upscaler = {}, {}
    adapter_files = metadata.get('adapter_files', [metadata.get('adapter_file', 'adapter.safetensors')])
    for name in adapter_files:
        with safe_open(path / name, framework='pt', device='cpu') as f:
            for key in f.keys():
                generator[key] = f.get_tensor(key)
    with safe_open(path / 'upsampler.safetensors', framework='pt', device='cpu') as f:
        for key in f.keys():
            upscaler[key] = f.get_tensor(key)
    expected = {name + suffix for name in generator_targets() for suffix in ('.lora_a', '.lora_b')}
    if set(generator) != expected or len(upscaler) != 326:
        raise ValueError('Expected all 416 raw generator tensors and their 326 matching upscaler tensors')
    if metadata.get('generator_weights', 'raw') != 'raw':
        raise ValueError('The selected checkpoint contains a different generator weight variant')
    if any(v.ndim != 2 or (v.shape[0] if k.endswith('.lora_a') else v.shape[1]) != 128 for k, v in generator.items()):
        raise ValueError('The released generator expects a rank-128 LoRA')
    for group in (generator, upscaler):
        if any(t.dtype != torch.float32 for t in group.values()):
            raise ValueError('The inference checkpoint must store raw float32 parameters')
    return InferenceWeights(generator, upscaler, metadata)
