"""MiniMax H3 source, reference-image, prompt and clean-audio conditioning."""

from contextlib import contextmanager
import gc
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps
import torch

from digitalhuman_h3.distributed import current_parallel_context, use_parallel_context
from digitalhuman_h3.model.components import configure_bundled_video_vae_tile_parallel
from digitalhuman_h3.model.condition_noise import minimax_h3_imgvid_cond_noise_aug_rows
from digitalhuman_h3.model.packed_tokens import minimax_h3_patchify_video_latent
from digitalhuman_h3.model.pipeline import MiniMaxH3NativePipeline
from digitalhuman_h3.codec import H3OnlineCodec


def _topology():
    dist = torch.distributed
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    return 0, 1, None


def _pipeline(model_root, device, context):
    rank, world, _ = _topology()
    return MiniMaxH3NativePipeline(
        model_root=model_root, variant="ref2va", device=device, parallel_context=context,
        rank=rank, world_size=world, defer_transformer=True, defer_text_encoder=True,
    )


@contextmanager
def _visual_rng(codec, wh, seed):
    vae = codec.video_vae
    h, w = vae.processor._align_to_total_patch_size(wh[1], wh[0])
    tiles = len(vae.split_tiles(h, False)[0]) * len(vae.split_tiles(w, False)[0])
    local_only = tiles < codec.video_parallel_world_size
    if local_only:
        configure_bundled_video_vae_tile_parallel(vae, group=None, rank=0, world_size=1)
    try:
        with torch.random.fork_rng(devices=[codec.device.index]):
            # Limit seeding to the CPU and the CUDA device assigned to this rank.
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        if local_only:
            codec.restore_video_parallel_state()


def _normalize(codec, latent):
    latent = latent.reshape(1, 24, *latent.shape[-3:]).float()
    mean = latent.new_tensor(codec.video_config["latents_mean"]).view(1, 24, 1, 1, 1)
    std = latent.new_tensor(codec.video_config["latents_std"]).view(1, 24, 1, 1, 1)
    return ((latent - mean) / std).cpu()


def _patch(latent):
    return minimax_h3_patchify_video_latent(latent, patch_size=(1, 2, 2))


def _encode_video(codec, frames, seed, prefix=False):
    try:
        count, h, w, _ = frames.shape
        vae = codec.video_vae
        pixels = torch.empty((1, 3, count, h, w), dtype=torch.float32, device=codec.device)
        for start in range(0, count, 16):
            # Windows cannot unlink a mapped file. A tensor or traceback can
            # retain the converter's input, so give it an independent block.
            if sys.platform == "win32" and isinstance(frames, np.memmap):
                chunk = np.array(frames[start:start+16], copy=True)
            else:
                chunk = frames[start:start+16]
            block = vae.processor.convert_numpy_to_tensor(chunk, codec.device)
            pixels[:, :, start:start+16].copy_(vae.processor.transform_tensor(block.unsqueeze(0)))
    finally:
        del frames
    with _visual_rng(codec, (w, h), seed):
        encoded = vae.encode_videos([pixels], transform_input=False, use_fp16_latent=True,
                                    encode_prefix=prefix)
    if prefix:
        latents, lead = encoded
        if lead != [0]:
            raise ValueError("Expected a five-frame temporal prefix with zero leading padding")
    else:
        latents = encoded
    return _normalize(codec, latents[0])


def _reference(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _hd_canvas(hd_reference, media):
    """Fit the full-resolution reference to the visible target and extend its edge pixels."""
    image = _reference(hd_reference)
    x, y, w, h = media.crop_xywh
    scale = min(w / image.width, h / image.height)
    rw, rh = max(1, round(scale * image.width)), max(1, round(scale * image.height))
    img = np.asarray(image.resize((rw, rh), Image.Resampling.LANCZOS))
    left = x + (w - rw) // 2
    top = y + (h - rh) // 2
    right = media.geometry["width"] - left - rw
    bottom = media.geometry["height"] - top - rh
    return np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="edge")


def _text(pipe, prompt, images, *, low_vram=False):
    """Encode the ordered image placeholders and user prompt with the H3 Qwen template."""
    pipe.load_text_encoder(stream_blocks=low_vram)
    try:
        tokenizer = pipe.tokenizer
        ids, tags = [], []

        def add_text(value):
            tokens = tokenizer(value, add_special_tokens=False)["input_ids"]
            ids.extend(tokens)
            tags.extend([1] * len(tokens))

        pixels = grid = None
        if images:
            processor = pipe.processor.image_processor
            batch = processor(images=images, return_tensors="pt")
            pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
            merge = int(processor.merge_size) ** 2
            for number, size in enumerate(grid, 1):
                add_text(f"<Picture {number}>: ")
                count = int(size.prod()) // merge
                ids.append(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
                ids.extend([tokenizer.convert_tokens_to_ids("<|image_pad|>")] * count)
                ids.append(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
                tags.extend([0] * (count + 2))
        add_text(prompt)
        hidden = pipe.text_encoder.encode_ids(torch.tensor(ids, dtype=torch.long),
                                              pixel_values=pixels, image_grid_thw=grid)
        return hidden.cpu(), torch.tensor(tags, dtype=torch.long)
    finally:
        pipe.release_text_encoder()


@torch.inference_mode()
def encode_conditions(model_root, media, prompt, reference_images, hd_reference, *, device, seed=42,
                      context=None, on_stage_end=None, low_vram=False):
    """Return CPU conditions for the full-clip H3 denoiser on every rank."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The H3 inference codec requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    context = context or current_parallel_context()
    rank, world, group = _topology()
    reference_images = list(reference_images)
    geom = media.geometry
    with use_parallel_context(context):
        codec = H3OnlineCodec(model_root, "ref2va", torch.device("cpu"),
                              video_parallel_group=group, video_parallel_rank=rank,
                              video_parallel_world_size=world, load_audio=True)
        codec.device = device
        codec.video_vae.encoder.to(device)
        codec.video_vae.quant_conv.to(device)
        native = _encode_video(codec, np.load(media.pixels_path, mmap_mode="r", allow_pickle=False), seed)
        images, ref_blocks, rows = [], [], []
        for path in reference_images:
            image = _reference(path)
            scale = 768 / min(image.size)
            wh = tuple(max(32, round(v * scale / 32) * 32) for v in image.size)
            image = image.resize(wh, Image.Resampling.LANCZOS)
            images.append(image)
            with _visual_rng(codec, wh, seed):
                latent = _normalize(codec, codec.video_vae.encode_images(image, use_fp16_latent=True)[0])
            h, w = latent.shape[-2:]
            ref_blocks.append(dict(kind="image", latent_h=h, latent_w=w))
            rows.append(minimax_h3_imgvid_cond_noise_aug_rows(
                _patch(latent), condition_shapes=[(1, h, w)], target_latent_t=geom["video_latent_t"],
                imgvid_cond_num_frames=len(reference_images), generator=torch.Generator().manual_seed(seed),
                noise_aug=.999,
            ))
        hd_rows = None
        if hd_reference is not None:
            hd = _hd_canvas(hd_reference, media)
            prefix = _encode_video(codec, np.repeat(hd[None], 5, axis=0), seed, prefix=True)
            if tuple(prefix.shape[2:]) != (2, geom["video_latent_h"], geom["video_latent_w"]):
                raise ValueError("HD prefix is not aligned with the output latent grid")
            hd_rows = _patch(prefix)
            del hd, prefix
        codec.video_vae.cpu()
        torch.cuda.empty_cache()

        samples = np.fromfile(media.pcm_path, dtype="<i2").reshape(-1, 2).copy()
        waveform = torch.from_numpy(samples).T.float().div_(32768.)
        codec.audio_vae.to(device)
        ticks = geom["audio_latent_t"]
        audio = codec.encode_audio(waveform, target_t=ticks)
        del codec, waveform
        gc.collect()
        torch.cuda.empty_cache()
        if on_stage_end is not None:
            on_stage_end("VAE conditioning")
        if rank == 0:
            print("Loading the text encoder and encoding the prompt", flush=True)
        pipe = _pipeline(model_root, device, context)
        text_hidden, text_tags = _text(pipe, prompt, images, low_vram=low_vram)
    return dict(lr_native=native, hd_anchor_rows=hd_rows, text_hidden=text_hidden,
                text_tags=text_tags, ref_blocks=ref_blocks, audio_rows=audio,
                condition_rows=torch.cat(rows) if rows else torch.empty((0, 96), dtype=torch.float32))


@torch.inference_mode()
def decode_output(model_root, output_latent, media, output, *, device, context=None):
    """Decode the complete latent once, crop to the target and mux the input's original audio."""
    rank, world, _ = _topology()
    context = context or current_parallel_context()
    device = torch.device(device)
    output = Path(output).expanduser().resolve()
    silent = Path(media.work_dir) / "decoded_video.mp4"
    with use_parallel_context(context):
        pipe = _pipeline(model_root, device, context)
        if world > 1 and media.frame_count >= 480:
            pipe.configure_inference_video_vae(balanced_cpu_output=True)
        x, y, w, h = media.crop_xywh
        pipe._decode_and_save_parallel(
            video_latents=output_latent, audio_latents=None, output_path=silent, fps=24,
            decode_audio=False, video_filter=f"crop={w}:{h}:{x}:{y}",
            published_video_frames=media.geometry["frame_count"], error_prefix="H3 video decode",
        )
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as f:
            tmp = Path(f.name)
        try:
            cmd = ["ffmpeg","-nostdin","-v","error","-y","-i",str(silent)]
            if media.has_audio:
                cmd += ["-i", media.source, "-map","0:v:0","-map","1:a:0","-c:a","aac",
                        "-b:a","192k","-af",f"atrim=duration={media.frame_count / 24}"]
            else:
                cmd += ["-map","0:v:0","-an"]
            # The native writer consumes every decoded shard. Trim the repeated tail
            # here so FFmpeg never closes the shard reader mid-write on long clips.
            cmd += ["-vf", f"trim=end_frame={media.frame_count},settb=1/24,setpts=N",
                    "-r", "24", "-c:v", "libx264", "-threads", "6", "-pix_fmt", "yuv420p",
                    "-preset", "veryfast", "-profile:v", "high", "-crf", "12",
                    "-video_track_timescale", "24000", "-movflags", "+faststart", str(tmp)]
            subprocess.run(cmd, check=True)
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return output
