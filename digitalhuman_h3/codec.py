from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .model.components import (
    configure_bundled_video_vae_tile_parallel,
    load_bundled_audio_vae,
    load_bundled_video_vae,
    partition_root,
    read_component_config,
)
from .model.condition_noise import minimax_h3_imgvid_cond_noise_aug_rows
from .model.geometry import MiniMaxH3Geometry
from .model.packed_tokens import minimax_h3_patchify_video_latent


@dataclass(frozen=True)
class EncodedAV:
    video_rows: torch.Tensor
    audio_rows: torch.Tensor
    condition_rows: torch.Tensor
    condition_latent_h: int
    condition_latent_w: int


@dataclass(frozen=True)
class EncodedVideoCondition:
    video_rows: torch.Tensor
    condition_rows: torch.Tensor
    condition_latent_h: int
    condition_latent_w: int


@torch.no_grad()
def encode_audio_rows(
    model: Any,
    config: dict[str, Any],
    waveform: torch.Tensor,
    *,
    target_t: int,
    device: torch.device,
) -> torch.Tensor:
    audio_data = model.preprocess(waveform.to(device).unsqueeze(1), 32000)
    latent = model.encoder(audio_data)
    if bool(getattr(model, "attn_proj", False)):
        latent = model.pre_block(latent.transpose(1, 2)).transpose(1, 2)
    latent = model.mean_proj(latent).float()
    if int(latent.shape[-1]) != 32:
        latent = latent.transpose(1, 2).contiguous()
    latent = latent.cpu()
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(1, 1, 32)
    std = torch.tensor(config["latents_std"], dtype=torch.float32).view(1, 1, 32)
    latent = (latent - mean) / std
    if int(latent.shape[1]) < target_t:
        latent = torch.nn.functional.pad(
            latent, (0, 0, 0, target_t - int(latent.shape[1]))
        )
    return latent[:, :target_t].reshape(2 * target_t, 32).contiguous()


def condition_image(
    first_frame: torch.Tensor,
    *,
    variant: str,
) -> Any:
    from PIL import Image

    image = Image.fromarray(first_frame.numpy(), mode="RGB")
    if variant == "fl2va":
        return image
    scale = 2048 / min(image.width, image.height)
    width = max(32, int(round(image.width * scale / 32)) * 32)
    height = max(32, int(round(image.height * scale / 32)) * 32)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _normalize_video_latent(
    latent: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, int, int]:
    if latent.ndim == 4:
        latent = latent[None]
    latent = latent.cpu().float()
    mean = torch.tensor(config["latents_mean"], dtype=torch.float32).view(
        1, 24, 1, 1, 1
    )
    std = torch.tensor(config["latents_std"], dtype=torch.float32).view(
        1, 24, 1, 1, 1
    )
    normalized = (latent - mean) / std
    rows = minimax_h3_patchify_video_latent(normalized, patch_size=(1, 2, 2))
    return rows.float(), int(latent.shape[-2]), int(latent.shape[-1])


class H3OnlineCodec:
    """Online video/audio latent extractor with optional video tile parallelism."""

    def __init__(
        self,
        model_root: str | Path,
        variant: str,
        device: torch.device,
        *,
        video_parallel_group: Any | None = None,
        video_parallel_rank: int = 0,
        video_parallel_world_size: int = 1,
        load_audio: bool = True,
    ) -> None:
        self.device = device
        self.video_parallel_group = video_parallel_group
        self.video_parallel_rank = video_parallel_rank
        self.video_parallel_world_size = video_parallel_world_size
        self.root = partition_root(model_root, variant)
        self.video_root = self.root / "video_vae"
        self.audio_root = self.root / "audio_vae"
        self.video_config = read_component_config(self.video_root)
        self.audio_config = (
            read_component_config(self.audio_root) if load_audio else None
        )
        self.video_vae = load_bundled_video_vae(
            self.video_root,
            tile_parallel_group=video_parallel_group,
            tile_parallel_rank=video_parallel_rank,
            tile_parallel_world_size=video_parallel_world_size,
        ).to(device, dtype=torch.float32).eval()
        self.audio_vae = (
            load_bundled_audio_vae(self.audio_root)
            .to(device, dtype=torch.float32)
            .eval()
            if load_audio
            else None
        )

    def restore_video_parallel_state(self) -> None:
        configure_bundled_video_vae_tile_parallel(
            self.video_vae,
            group=self.video_parallel_group,
            rank=self.video_parallel_rank,
            world_size=self.video_parallel_world_size,
        )

    @torch.no_grad()
    def encode_video_condition(
        self,
        *,
        frames: torch.Tensor,
        image: Any | None,
        geometry: MiniMaxH3Geometry,
        variant: str,
        seed: int,
        condition_generator: torch.Generator,
        condition_noise_aug: float = 0.999,
    ) -> EncodedVideoCondition:
        devices = [self.device.index] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(seed)
            video_latent = self.video_vae.encode_videos(
                frames.numpy(), use_fp16_latent=True
            )[0]
        video_rows, _, _ = _normalize_video_latent(
            video_latent, self.video_config
        )
        if image is None:
            return EncodedVideoCondition(
                video_rows=video_rows,
                condition_rows=torch.empty(0, 96, dtype=torch.float32),
                condition_latent_h=0,
                condition_latent_w=0,
            )
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(seed)
            condition_latent = self.video_vae.encode_images(
                image, use_fp16_latent=True
            )[0]
        condition_rows, condition_h, condition_w = _normalize_video_latent(
            condition_latent, self.video_config
        )
        if variant == "fl2va":
            condition_rows = minimax_h3_imgvid_cond_noise_aug_rows(
                condition_rows,
                condition_shapes=[(1, condition_h, condition_w)],
                target_latent_t=geometry.video_latent_t,
                imgvid_cond_num_frames=1,
                generator=condition_generator,
                noise_aug=condition_noise_aug,
            )
        return EncodedVideoCondition(
            video_rows=video_rows,
            condition_rows=condition_rows,
            condition_latent_h=condition_h,
            condition_latent_w=condition_w,
        )

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor, *, target_t: int) -> torch.Tensor:
        model = self.audio_vae
        if model is None or self.audio_config is None:
            raise RuntimeError("audio VAE is not loaded on this rank")
        return encode_audio_rows(
            model,
            self.audio_config,
            waveform,
            target_t=target_t,
            device=self.device,
        )

    @torch.no_grad()
    def encode(
        self,
        *,
        frames: torch.Tensor,
        waveform: torch.Tensor,
        image: Any,
        geometry: MiniMaxH3Geometry,
        variant: str,
        seed: int,
        condition_noise_aug: float = 0.999,
    ) -> EncodedAV:
        visual = self.encode_video_condition(
            frames=frames,
            image=image,
            geometry=geometry,
            variant=variant,
            seed=seed,
            condition_generator=torch.Generator(device="cpu").manual_seed(seed),
            condition_noise_aug=condition_noise_aug,
        )
        return EncodedAV(
            video_rows=visual.video_rows,
            audio_rows=self.encode_audio(
                waveform,
                target_t=geometry.audio_latent_t,
            ),
            condition_rows=visual.condition_rows,
            condition_latent_h=visual.condition_latent_h,
            condition_latent_w=visual.condition_latent_w,
        )


def broadcast_encoded(
    encoded: EncodedAV | None,
    *,
    device: torch.device,
    group: Any | None = None,
    src: int = 0,
) -> EncodedAV:
    if encoded is None:
        meta = torch.empty(5, dtype=torch.long, device=device)
    else:
        meta = torch.tensor(
            [
                encoded.video_rows.shape[0],
                encoded.audio_rows.shape[0],
                encoded.condition_rows.shape[0],
                encoded.condition_latent_h,
                encoded.condition_latent_w,
            ],
            dtype=torch.long,
            device=device,
        )
    torch.distributed.broadcast(meta, src=src, group=group)
    video_n, audio_n, condition_n, condition_h, condition_w = (
        int(value) for value in meta.tolist()
    )

    def send(value: torch.Tensor | None, shape: tuple[int, int]) -> torch.Tensor:
        tensor = (
            torch.empty(shape, dtype=torch.float32, device=device)
            if value is None
            else value.to(device=device, dtype=torch.float32)
        )
        torch.distributed.broadcast(tensor, src=src, group=group)
        return tensor

    return EncodedAV(
        video_rows=send(None if encoded is None else encoded.video_rows, (video_n, 96)),
        audio_rows=send(None if encoded is None else encoded.audio_rows, (audio_n, 32)),
        condition_rows=send(
            None if encoded is None else encoded.condition_rows,
            (condition_n, 96),
        ),
        condition_latent_h=condition_h,
        condition_latent_w=condition_w,
    )


__all__ = [
    "EncodedAV",
    "EncodedVideoCondition",
    "H3OnlineCodec",
    "broadcast_encoded",
    "condition_image",
    "encode_audio_rows",
]
