# Modified for the TaoMate H3-VSR full-sequence video decode path.
"""Decode and save native MiniMax H3 audio-video outputs."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import tempfile
import time
import types
import weakref
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from .components import (
    configure_bundled_video_vae_tile_parallel,
    load_bundled_audio_vae,
    load_bundled_video_vae,
    read_component_config,
)
from .packed_tokens import minimax_h3_patchify_video_latent
from ..video_vae_receipt import (
    BALANCED_LOCAL_TEMPORAL_OUTPUT_SCHEMA,
    LOCAL_TEMPORAL_OUTPUT_SCHEMA,
    TEMPORAL_WINDOW_DP_LOCAL_OUTPUT_SCHEMA,
    balanced_temporal_frame_shard,
    balanced_temporal_window_shard,
)


def _reverse_normalize(
    latent: torch.Tensor,
    *,
    mean_values: list[float],
    std_values: list[float],
) -> torch.Tensor:
    mean = torch.as_tensor(mean_values, dtype=latent.dtype, device=latent.device)
    std = torch.as_tensor(std_values, dtype=latent.dtype, device=latent.device)
    if mean.ndim != 1 or mean.shape != std.shape or int(latent.shape[1]) != int(mean.numel()):
        raise ValueError("H3 VAE latent normalization geometry differs")
    shape = [1] * latent.ndim
    shape[1] = int(mean.numel())
    return latent * std.view(shape) + mean.view(shape)


def _canonical_video(
    frames: torch.Tensor,
    *,
    batch_size: int,
    preserve_dtype: bool = False,
) -> torch.Tensor:
    if frames.ndim == 4:
        frames = frames.reshape(batch_size, -1, *frames.shape[1:]).transpose(1, 2)
    if frames.ndim != 5 or int(frames.shape[0]) != batch_size:
        raise ValueError(f"unexpected decoded H3 video shape {tuple(frames.shape)}")
    if preserve_dtype:
        return frames.contiguous()
    return frames.float().contiguous()


class H3LatentDecoder:
    """Native H3 VAE with full-resolution, time-balanced CPU output for long clips."""
    def __init__(
        self,
        *,
        video_vae_root: Path,
        audio_vae_root: Path,
        video_parallel_group: Any | None = None,
        video_parallel_rank: int = 0,
        video_parallel_world_size: int = 1,
        load_audio: bool = True,
    ) -> None:
        self.video_parallel_group = video_parallel_group
        self.video_parallel_rank = video_parallel_rank
        self.video_parallel_world_size = video_parallel_world_size
        self.video_config = read_component_config(video_vae_root)
        self.audio_config = read_component_config(audio_vae_root) if load_audio else None
        self.video_vae = load_bundled_video_vae(
            video_vae_root,
            tile_parallel_group=video_parallel_group,
            tile_parallel_rank=video_parallel_rank,
            tile_parallel_world_size=video_parallel_world_size,
        ).cpu().eval()
        self.audio_vae = (
            load_bundled_audio_vae(audio_vae_root).cpu().eval()
            if load_audio
            else None
        )
        self._video_vae_fp8_linears_enabled = False
        self._video_vae_fp8_attention_enabled = False
        self._video_vae_exact_fusions_enabled = False
        self._video_vae_mlp_spatial_stride = 1
        self._video_vae_attention_kv_spatial_stride = 1
        self._video_vae_temporal_token_overlap: int | None = None
        self._video_vae_cpu_temporal_output_enabled = False
        self._video_vae_temporal_window_dp_enabled = False
        self._video_vae_temporal_window_microbatch_size = 1
        self._video_vae_gpu_rgb24_output_enabled = False
        self._video_vae_original_decode_temporal_streaming: Any | None = None
        self.last_video_decode_receipt: dict[str, Any] | None = None
        self.video_vae_fp8_receipt: dict[str, Any] | None = None
        self.video_vae_fp8_attention_receipt: dict[str, Any] | None = None
        self.video_vae_exact_fusions_receipt: dict[str, Any] | None = None
        self.video_vae_sparse_token_receipt: dict[str, Any] | None = None

    def enable_video_vae_cpu_temporal_output(
        self,
        *,
        balanced_across_ranks: bool = False,
    ) -> None:
        """Keep the assembled decoded video on CPU while VAE tiles stay on CUDA."""

        video_vae = self.video_vae.model
        if self._video_vae_cpu_temporal_output_enabled:
            return
        self._video_vae_original_decode_temporal_streaming = (
            video_vae._decode_temporal_streaming
        )
        decoder_ref = weakref.ref(self)
        video_parallel_rank = self.video_parallel_rank
        video_parallel_world_size = self.video_parallel_world_size
        retain_full_output = video_parallel_rank == 0 and not balanced_across_ranks

        def decode_temporal_streaming(
            active_vae: Any,
            z: torch.Tensor,
            z_head: torch.Tensor | None,
            z_tail: torch.Tensor | None,
            num_chunks: int,
            pad_tokens: int,
            temporal_cat_dtype: torch.dtype | None,
        ) -> torch.Tensor:
            total_frames, pad_frames, output_frames = (
                active_vae._decode_temporal_output_frame_plan(
                    z, z_head, z_tail, num_chunks, pad_tokens
                )
            )
            if output_frames <= 0:
                raise ValueError(
                    "decode_temporal streaming planned non-positive "
                    f"output_frames={output_frames} total_frames={total_frames} "
                    f"pad_frames={pad_frames}"
                )

            if balanced_across_ranks:
                retained_frame_start, retained_output_frames = (
                    balanced_temporal_frame_shard(
                        output_frames,
                        rank=video_parallel_rank,
                        world_size=video_parallel_world_size,
                    )
                )
            else:
                retained_frame_start = 0
                retained_output_frames = output_frames if retain_full_output else 1

            chunk_dec = active_vae.tokens_chunk_size * active_vae.vae_ratio_t
            split_count = int(active_vae.token_drop > 0) + 1
            decoded = None
            return_frame = None
            decoded_overlap = None
            copy_stream = (
                torch.cuda.Stream(device=z.device)
                if balanced_across_ranks and z.device.type == "cuda"
                else None
            )
            write_pos = 0
            logical_frames = 0
            dropped_frames = 0

            def copy_part_to_host(
                destination: torch.Tensor,
                source: torch.Tensor,
            ) -> None:
                if copy_stream is None:
                    destination.copy_(source.detach().to(device="cpu"))
                    return
                compute_stream = torch.cuda.current_stream(device=source.device)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_stream(compute_stream)
                    destination.copy_(source.detach(), non_blocking=True)
                    source.record_stream(copy_stream)

            def write_part(part: torch.Tensor) -> None:
                nonlocal decoded, return_frame, write_pos
                nonlocal logical_frames, dropped_frames
                part_frames = int(part.shape[2])
                if part_frames <= 0:
                    return
                logical_frames += part_frames
                if (retain_full_output or balanced_across_ranks) and decoded is None:
                    output_shape = list(part.shape)
                    output_shape[2] = retained_output_frames
                    decoded = torch.empty(
                        output_shape,
                        dtype=part.dtype,
                        device=torch.device("cpu"),
                        pin_memory=copy_stream is not None,
                    )
                remaining = output_frames - write_pos
                copy_frames = min(part_frames, max(0, remaining))
                if copy_frames > 0:
                    if balanced_across_ranks:
                        global_start = write_pos
                        global_stop = write_pos + copy_frames
                        retained_stop = retained_frame_start + retained_output_frames
                        copy_start = max(global_start, retained_frame_start)
                        copy_stop = min(global_stop, retained_stop)
                        if copy_stop > copy_start:
                            part_start = copy_start - global_start
                            part_stop = copy_stop - global_start
                            destination_start = copy_start - retained_frame_start
                            destination_stop = copy_stop - retained_frame_start
                            assert decoded is not None
                            copy_part_to_host(
                                decoded[
                                    :,
                                    :,
                                    destination_start:destination_stop,
                                    :,
                                    :,
                                ],
                                part[:, :, part_start:part_stop],
                            )
                    elif retain_full_output:
                        host_part = part[:, :, :copy_frames].detach().to(
                            device=torch.device("cpu")
                        )
                        assert decoded is not None
                        decoded[
                            :, :, write_pos : write_pos + copy_frames, :, :
                        ].copy_(host_part)
                        del host_part
                    elif return_frame is None:
                        return_frame = (
                            part[:, :, :1]
                            .detach()
                            .to(device=torch.device("cpu"))
                            .contiguous()
                        )
                    write_pos += copy_frames
                dropped_frames += part_frames - copy_frames

            for chunk_index in range(num_chunks):
                token_start = chunk_index * active_vae.tokens_chunk_size
                token_end = (
                    token_start
                    + active_vae.tokens_chunk_size
                    + active_vae.token_overlap
                )
                clip_z = z[:, :, token_start:token_end, :, :]
                if chunk_index == 0 and z_head is not None:
                    clip_z = torch.cat([z_head, clip_z], dim=2)
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    clip_z = torch.cat([clip_z, z_tail], dim=2)

                clip_decoded = active_vae._adaptive_decode(clip_z)
                if (
                    temporal_cat_dtype is not None
                    and clip_decoded.dtype != temporal_cat_dtype
                ):
                    clip_decoded = clip_decoded.to(temporal_cat_dtype)
                if clip_decoded.device != z.device:
                    clip_decoded = clip_decoded.to(z.device)

                decoded_tail = None
                if chunk_index == 0 and z_head is not None:
                    write_part(
                        clip_decoded[
                            :,
                            :,
                            active_vae.vae_ratio_t - 1 : active_vae.vae_ratio_t,
                            :,
                            :,
                        ]
                    )
                    clip_decoded = clip_decoded[
                        :, :, active_vae.vae_ratio_t :, :, :
                    ]
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    decoded_tail = clip_decoded[:, :, -1:, :, :]
                    clip_decoded = clip_decoded[
                        :, :, : -active_vae.vae_ratio_t, :, :
                    ]

                for split_index in range(split_count):
                    frame_start = split_index * chunk_dec
                    frame_end = min(
                        frame_start + chunk_dec, int(clip_decoded.shape[2])
                    )
                    clip_chunk = clip_decoded[
                        :, :, frame_start:frame_end, :, :
                    ]
                    clip_chunk = clip_chunk[
                        :, :, active_vae.frame_pre_padding :, :, :
                    ]
                    if split_index == 0:
                        if decoded_overlap is not None:
                            clip_chunk = active_vae.blend(
                                decoded_overlap,
                                clip_chunk,
                                active_vae.frame_overlap,
                                dim=-3,
                            )
                            decoded_overlap = None
                        write_part(clip_chunk)
                    else:
                        decoded_overlap = clip_chunk.contiguous()

                if chunk_index == num_chunks - 1:
                    if decoded_overlap is not None:
                        write_part(decoded_overlap)
                        decoded_overlap = None
                    if decoded_tail is not None:
                        write_part(decoded_tail)
                del clip_decoded, clip_z

            if copy_stream is not None:
                copy_stream.synchronize()

            if (retain_full_output or balanced_across_ranks) and decoded is None:
                raise RuntimeError(
                    "decode_temporal streaming produced no output tensor"
                )
            if (
                not retain_full_output
                and not balanced_across_ranks
                and return_frame is None
            ):
                raise RuntimeError(
                    "decode_temporal streaming produced no return frame"
                )
            if (
                logical_frames != total_frames
                or dropped_frames != pad_frames
                or write_pos != output_frames
            ):
                raise RuntimeError(
                    "decode_temporal streaming frame plan mismatch: "
                    f"logical_frames={logical_frames} total_frames={total_frames} "
                    f"dropped_frames={dropped_frames} pad_frames={pad_frames} "
                    f"write_pos={write_pos} output_frames={output_frames}"
                )
            decoder = decoder_ref()
            if decoder is None:
                raise RuntimeError(
                    "Video VAE temporal-output decoder was released during decode"
                )
            decoder.last_video_decode_receipt = {
                "schema": (
                    BALANCED_LOCAL_TEMPORAL_OUTPUT_SCHEMA
                    if balanced_across_ranks
                    else LOCAL_TEMPORAL_OUTPUT_SCHEMA
                ),
                "video_parallel_rank": video_parallel_rank,
                "video_parallel_world_size": video_parallel_world_size,
                "output_retained_rank0_only": not balanced_across_ranks,
                "full_output_retained": (
                    video_parallel_world_size == 1
                    if balanced_across_ranks
                    else retain_full_output
                ),
                "logical_frames": logical_frames,
                "dropped_frames": dropped_frames,
                "output_frames": output_frames,
                "retained_output_frames": retained_output_frames,
                "async_d2h": copy_stream is not None,
            }
            if balanced_across_ranks:
                decoder.last_video_decode_receipt["retained_frame_start"] = (
                    retained_frame_start
                )
            return (
                decoded
                if (retain_full_output or balanced_across_ranks)
                else return_frame
            )

        video_vae._decode_temporal_streaming = types.MethodType(
            decode_temporal_streaming,
            video_vae,
        )
        self._video_vae_cpu_temporal_output_enabled = True

    def decode_video(
        self,
        *,
        video_latents: torch.Tensor,
        device: torch.device,
        offload_after_decode: bool = True,
    ) -> torch.Tensor:
        self.last_video_decode_receipt = None
        video_vae = self.video_vae.to(device).eval()
        try:
            height, width = (int(v) * video_vae.vae_ratio for v in video_latents.shape[-2:])
            tile_count = len(video_vae.split_tiles(height, True)[0]) * len(video_vae.split_tiles(width, True)[0])
            # An empty tile rank cannot participate in the native variable-shape
            # gather. Decode locally on each rank when the grid is too small.
            local_only = tile_count < self.video_parallel_world_size
            configure_bundled_video_vae_tile_parallel(
                video_vae,
                group=None if local_only else self.video_parallel_group,
                rank=0 if local_only else self.video_parallel_rank,
                world_size=1 if local_only else self.video_parallel_world_size,
            )
            visual = _reverse_normalize(
                video_latents.to(device=device, dtype=torch.float32),
                mean_values=self.video_config["latents_mean"],
                std_values=self.video_config["latents_std"],
            )
            prepare = getattr(video_vae, "prepare_decoder_autocast_weights", None)
            if callable(prepare):
                prepare(torch.float16)
            with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                frames = video_vae.processor.revert_tensor(video_vae.decode_base(visual))
            frames = _canonical_video(
                frames,
                batch_size=int(video_latents.shape[0]),
                preserve_dtype=self._video_vae_gpu_rgb24_output_enabled,
            ).cpu()
            return frames
        finally:
            if offload_after_decode:
                self.video_vae.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    def decode_audio(
        self,
        *,
        audio_latents: torch.Tensor,
        device: torch.device,
        offload_after_decode: bool = True,
    ) -> tuple[torch.Tensor, int]:
        if self.audio_vae is None or self.audio_config is None:
            raise RuntimeError("H3 audio VAE decoder is not loaded on this rank")
        audio_vae = self.audio_vae.to(device).eval()
        try:
            audio = _reverse_normalize(
                audio_latents.to(device=device, dtype=torch.float32),
                mean_values=self.audio_config["latents_mean"],
                std_values=self.audio_config["latents_std"],
            )
            with torch.inference_mode():
                waveform = audio_vae.decode(audio)
            if waveform.ndim != 3 or int(waveform.shape[1]) != 1:
                raise ValueError(
                    f"unexpected decoded H3 audio shape {tuple(waveform.shape)}"
                )
            waveform = waveform.permute(1, 0, 2).contiguous().float().cpu()
            return waveform, int(audio_vae.sample_rate)
        finally:
            if offload_after_decode:
                self.audio_vae.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

def save_h3_video_mp4(
    path: Path,
    *,
    frames: torch.Tensor,
    fps: int,
    video_filter: str | None = None,
    published_frames: int | None = None,
    crf: int = 12,
    verify_decode: bool = True,
) -> Path:
    """Atomically publish a decodable video-only H3 segment."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    if (
        frames.ndim != 5
        or int(frames.shape[0]) != 1
        or int(frames.shape[1]) != 3
    ):
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if int(frames.shape[2]) < 1 or fps <= 0:
        raise ValueError("H3 video output requires frames and a positive fps")
    if video_filter is not None and published_frames is None:
        raise ValueError("filtered H3 video output requires published_frames")
    if published_frames is not None and published_frames < 1:
        raise ValueError("published H3 video frame count must be positive")
    if not 0 <= crf <= 51:
        raise ValueError("H3 video CRF must be in [0, 51]")
    video = frames[0].permute(1, 2, 3, 0).detach().cpu().numpy()
    if frames.dtype != torch.uint8:
        video = (video.clip(0, 1) * 255.0).round().astype("uint8")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-video-") as temporary:
        encoded = Path(temporary) / "video.mp4"
        frame_height, frame_width = video.shape[1:3]
        command = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{frame_width}x{frame_height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
        ]
        if video_filter is not None:
            command.extend(("-vf", video_filter))
        if published_frames is not None:
            command.extend(("-frames:v", str(published_frames)))
        command.extend(
            (
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                str(encoded),
            )
        )
        process = subprocess.run(
            command,
            input=video.tobytes(),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if process.returncode != 0:
            detail = process.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        if verify_decode:
            verify = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(encoded),
                    "-map",
                    "0:v:0",
                    "-f",
                    "null",
                    "-",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if verify.returncode != 0:
                detail = verify.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"H3 MP4 video decode verification failed: {detail}"
                )
        published_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(encoded, published_temp)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)

def write_h3_rgb24_shard(
    path: Path,
    *,
    frames: torch.Tensor,
    frame_start: int,
) -> dict[str, Any]:
    """Write one contiguous decoded-frame shard without a giant bytes copy."""

    if frames.ndim != 5 or int(frames.shape[0]) != 1 or int(frames.shape[1]) != 3:
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if frame_start < 0:
        raise ValueError("H3 RGB24 shard frame start must be non-negative")
    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    video = frames[0].permute(1, 2, 3, 0).detach().cpu().contiguous().numpy()
    if frames.dtype != torch.uint8:
        video = (video.clip(0, 1) * 255.0).round().astype("uint8")
    frame_count, frame_height, frame_width = video.shape[:3]
    with path.open("wb") as handle:
        video.tofile(handle)
    return {
        "path": str(path.resolve(strict=True)),
        "frame_start": int(frame_start),
        "frame_count": int(frame_count),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "rgb24_bytes": int(video.nbytes),
    }

def save_h3_video_mp4_from_rgb24_shards(
    path: Path,
    *,
    shards: Sequence[Mapping[str, Any]],
    fps: int,
    video_filter: str | None = None,
    published_frames: int | None = None,
    crf: int = 12,
    verify_decode: bool = True,
) -> Path:
    """Encode ordered RGB24 shard files with the canonical H3 video settings."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    if not shards or fps <= 0:
        raise ValueError("H3 sharded video output requires frames and a positive fps")
    if video_filter is not None and published_frames is None:
        raise ValueError("filtered H3 video output requires published_frames")
    if published_frames is not None and published_frames < 1:
        raise ValueError("published H3 video frame count must be positive")
    if not 0 <= crf <= 51:
        raise ValueError("H3 video CRF must be in [0, 51]")

    ordered = sorted(shards, key=lambda item: int(item["frame_start"]))
    frame_width = int(ordered[0]["frame_width"])
    frame_height = int(ordered[0]["frame_height"])
    next_frame = 0
    shard_paths: list[Path] = []
    for shard in ordered:
        frame_start = int(shard["frame_start"])
        frame_count = int(shard["frame_count"])
        if frame_start != next_frame:
            raise RuntimeError("H3 RGB24 frame shards are not contiguous")
        if (
            int(shard["frame_width"]) != frame_width
            or int(shard["frame_height"]) != frame_height
        ):
            raise RuntimeError("H3 RGB24 frame shard geometry differs")
        expected_bytes = frame_count * frame_width * frame_height * 3
        shard_path = Path(str(shard["path"])).resolve(strict=True)
        if int(shard["rgb24_bytes"]) != expected_bytes:
            raise RuntimeError("H3 RGB24 frame shard byte count differs")
        if shard_path.stat().st_size != expected_bytes:
            raise RuntimeError("H3 RGB24 frame shard file size differs")
        shard_paths.append(shard_path)
        next_frame += frame_count
    if next_frame < 1:
        raise ValueError("H3 sharded video output cannot be empty")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-video-") as temporary:
        encoded = Path(temporary) / "video.mp4"
        command = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{frame_width}x{frame_height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
        ]
        if video_filter is not None:
            command.extend(("-vf", video_filter))
        if published_frames is not None:
            command.extend(("-frames:v", str(published_frames)))
        command.extend(
            (
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                str(encoded),
            )
        )
        with tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            assert process.stdin is not None
            try:
                for shard_path in shard_paths:
                    with shard_path.open("rb") as handle:
                        shutil.copyfileobj(
                            handle,
                            process.stdin,
                            length=16 * 1024 * 1024,
                        )
                process.stdin.close()
                returncode = process.wait()
            except BaseException:
                process.kill()
                process.wait()
                raise
            stderr_file.seek(0)
            stderr = stderr_file.read()
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        if verify_decode:
            verify = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(encoded),
                    "-map",
                    "0:v:0",
                    "-f",
                    "null",
                    "-",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if verify.returncode != 0:
                detail = verify.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"H3 MP4 video decode verification failed: {detail}"
                )
        published_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(encoded, published_temp)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)

def save_h3_mp4(
    path: Path,
    *,
    frames: torch.Tensor,
    audio: torch.Tensor,
    fps: int,
    sample_rate: int,
    lossless_audio_path: Path | None = None,
) -> Path:
    """Publish one decodable MP4 and, when requested, decoded float WAV audio."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    lossless_audio = None
    if lossless_audio_path is not None:
        lossless_audio = lossless_audio_path.expanduser().resolve()
        if (
            lossless_audio.suffix.lower() != ".wav"
            or lossless_audio.parent != path.parent
        ):
            raise ValueError(
                "H3 lossless audio sidecar must be a WAV beside the decoded MP4"
            )
    if frames.ndim != 5 or int(frames.shape[0]) != 1 or int(frames.shape[1]) != 3:
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if audio.ndim != 3 or int(audio.shape[0]) != 1 or int(audio.shape[1]) not in {1, 2}:
        raise ValueError(f"unexpected H3 output audio shape {tuple(audio.shape)}")
    if int(frames.shape[2]) < 1 or int(audio.shape[2]) < 1:
        raise ValueError("H3 decoded output cannot contain empty video or audio")
    if fps <= 0 or sample_rate <= 0:
        raise ValueError("H3 output fps and sample rate must be positive")
    video = frames[0].permute(1, 2, 3, 0).detach().clamp(0, 1).cpu().numpy()
    video = (video * 255.0).round().astype("uint8")
    waveform = audio[0].detach().float().transpose(0, 1).cpu().numpy()
    if not waveform.any():
        raise RuntimeError("H3 decoded audio is exactly silent")
    wavfile = importlib.import_module("scipy.io.wavfile")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-output-") as temporary:
        root = Path(temporary)
        silent = root / "video.mp4"
        wav = root / "audio.wav"
        muxed = root / "audio_video.mp4"
        frame_height, frame_width = video.shape[1:3]
        encode = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{frame_width}x{frame_height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
                str(silent),
            ],
            input=video.tobytes(),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if encode.returncode != 0:
            detail = encode.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        # Preserve the existing mux behavior while allowing quality evaluation
        # to retain the original decoded float samples before AAC encoding.
        wavfile.write(wav, sample_rate, waveform.clip(-1, 1))
        mux = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(silent),
                "-i",
                str(wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-ar",
                str(sample_rate),
                "-ac",
                str(waveform.shape[1]),
                "-shortest",
                "-movflags",
                "+faststart",
                str(muxed),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if mux.returncode != 0:
            detail = mux.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to mux H3 audio/video: {detail}")
        verify = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-xerror",
                "-i",
                str(muxed),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-f",
                "null",
                "-",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if verify.returncode != 0:
            detail = verify.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"H3 MP4 video/audio decode verification failed: {detail}"
            )
        published_temp: Path | None = None
        lossless_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(muxed, published_temp)
            if lossless_audio is not None:
                with tempfile.NamedTemporaryFile(
                    prefix=f".{lossless_audio.name}.",
                    suffix=".wav",
                    dir=path.parent,
                    delete=False,
                ) as handle:
                    lossless_temp = Path(handle.name)
                wavfile.write(lossless_temp, sample_rate, waveform)
                lossless_temp.replace(lossless_audio)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
            if lossless_temp is not None:
                lossless_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)
