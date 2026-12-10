"""Spatial residual extension of LBH-123-AI's MIT-licensed MiniMax H3 latent resizer.

See third_party/latent-upscaler-MIT.txt for the upstream copyright and license.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class _Conv3d(nn.Conv3d):
    """Tile only the 3x3x3 convolution; normalization still sees the full sequence."""
    def __init__(self, cin, cout):
        super().__init__(cin, cout, 3, padding=1)

    def forward(self, x):
        if x.shape[2] < 96 or x.shape[-2] < 128:
            return super().forward(x)
        output = None
        for start in range(0, x.shape[2], 24):
            end = min(start + 24, x.shape[2])
            lo, hi = max(start - 1, 0), min(end + 1, x.shape[2])
            tile = super().forward(x[:, :, lo:hi].contiguous())
            if output is None:
                output = tile.new_empty(tile.shape[:2] + (x.shape[2],) + tile.shape[-2:])
            output[:, :, start:end].copy_(tile[:, :, start-lo:end-lo])
        return output


class _ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32, width), nn.SiLU(), _Conv3d(width, width))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(64, 2 * width))
        self.out_norm = nn.GroupNorm(32, width)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(0.1), _Conv3d(width, width))

    def forward(self, x, embedding):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(embedding).to(h.dtype)[:, :, None, None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class _TemporalConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(32, width)
        self.dwconv = nn.Conv3d(width, width, (5, 1, 1), padding=(2, 0, 0), groups=width)
        self.pwconv = nn.Conv3d(width, width, 1)

    def forward(self, x):
        return x + self.pwconv(self.dwconv(F.silu(self.norm(x))))


class _SpatialResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1), groups=width)
        self.pointwise = nn.Conv3d(width, width, 1)

    def forward(self, x):
        return x + self.pointwise(F.silu(self.depthwise(x)))


def _blocks(width, count):
    blocks = nn.ModuleList()
    for i in range(count):
        blocks.append(_ResidualBlock(width))
        if i % 2 == 0:
            blocks.append(_TemporalConv(width))
    return blocks


class _SpatialResizer(nn.Module):
    def __init__(self, state):
        super().__init__()
        width, channels = state['conv_in.weight'].shape[:2]
        self.conv_in = _Conv3d(channels, width)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = _blocks(width, sum(k.startswith('in_blocks.') and k.endswith('in_layers.2.weight') for k in state))
        self.out_blocks = _blocks(width, sum(k.startswith('out_blocks.') and k.endswith('in_layers.2.weight') for k in state))
        self.norm_out = nn.GroupNorm(32, width)
        self.conv_out = _Conv3d(width, channels)
        self.spatial_residual = _SpatialResidual(width)

    def forward(self, x, size):
        if tuple(x.shape[2:]) == tuple(size):
            return x
        scale = math.sqrt((size[-2] * size[-1]) / (x.shape[-2] * x.shape[-1]))
        embedding = self.embed(x.new_tensor([[scale - 1.0]])).expand(x.shape[0], -1)
        x = self.conv_in(x)
        for block in self.in_blocks:
            x = block(x, embedding) if isinstance(block, _ResidualBlock) else block(x)
        x = self.spatial_residual(F.interpolate(x, size=size, mode='trilinear', align_corners=False))
        for block in self.out_blocks:
            x = block(x, embedding) if isinstance(block, _ResidualBlock) else block(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class LatentUpscaler(nn.Module):
    """Receive native LR latents, apply the trained affine and emit native HR latents."""
    def __init__(self, state, video_config):
        super().__init__()
        with torch.device('meta'):
            self.model = _SpatialResizer(state)
        self.model.load_state_dict(state, strict=True, assign=True)
        self.model.requires_grad_(False).eval()
        self.register_buffer('mean', torch.tensor(video_config['latents_mean'], dtype=torch.float32).view(1, -1, 1, 1, 1))
        self.register_buffer('std', torch.tensor(video_config['latents_std'], dtype=torch.float32).view(1, -1, 1, 1, 1))

    def forward(self, lr_native, target_thw):
        x = (lr_native.float() - self.mean) / self.std
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            restored = self.model(x, tuple(target_thw))
        return restored.float() * self.std + self.mean
