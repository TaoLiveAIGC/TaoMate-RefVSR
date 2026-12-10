"""Single-node distributed video restoration."""
import gc
import os
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from digitalhuman_h3.distributed import ParallelContext, use_parallel_context
from digitalhuman_h3.model.components import partition_root, read_component_config
from digitalhuman_h3.model.pipeline import MiniMaxH3NativePipeline

from .conditioning import decode_output, encode_conditions
from .engine import denoise_latents, upscale_latents
from .media import PreparedMedia, prepare_media
from .weights import load_weights


def parallel_groups(tp, ulysses, rank):
    tensor = [dist.new_group(list(range(i * tp, (i + 1) * tp))) for i in range(ulysses)]
    sequence = [dist.new_group(list(range(i, tp * ulysses, tp))) for i in range(tp)]
    return ParallelContext(tp_world_size=tp, tp_rank=rank % tp, tp_group=tensor[rank // tp],
                           ulysses_world_size=ulysses, ulysses_rank=rank // tp,
                           ulysses_group=sequence[rank % tp])


def free_cached_memory():
    gc.collect()
    torch.cuda.empty_cache()


def restore(args):
    rank, local_rank, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != args.tp * args.ulysses or int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        raise ValueError("Use one node with TP × Ulysses CUDA devices.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=3))
    try:
        context = parallel_groups(args.tp, args.ulysses, rank)
        with ExitStack() as stack, use_parallel_context(context):
            directory = [None]
            if rank == 0:
                if args.work_dir:
                    args.work_dir.mkdir(parents=True, exist_ok=True)
                directory[0] = stack.enter_context(TemporaryDirectory(prefix="h3vsr-", dir=args.work_dir))
                print("Preparing source video and audio", flush=True)
                prepare_media(args.input, work_dir=Path(directory[0]), scale=args.scale, output_wh=args.size)
            dist.broadcast_object_list(directory, src=0, device=device)
            stack.enter_context(torch.inference_mode())
            media = PreparedMedia.load(Path(directory[0]))
            sigma = args.sigma
            if rank == 0:
                print("Encoding video, text and ordered references", flush=True)
                print("Input frames:", media.frame_count, "HD prefix frames:", 5 if args.hd_reference else 0, flush=True)
            shared = encode_conditions(args.model_root, media, args.prompt, args.ref, args.hd_reference,
                                       device=device, seed=args.seed, context=context)
            free_cached_memory()
            geom = media.geometry
            target = tuple(geom[key] for key in ("video_latent_t", "video_latent_h", "video_latent_w"))
            weights = load_weights(args.weights)
            config = read_component_config(partition_root(args.model_root, "ref2va") / "video_vae")
            if rank == 0:
                print("Upscaling the full video latent", flush=True)
            clean = upscale_latents(shared.pop("lr_native"), target, weights.upscaler_state, config, device)
            free_cached_memory()
            if rank == 0:
                print("Loading the H3 backbone and RAW adapter", flush=True)
            pipe = MiniMaxH3NativePipeline(model_root=args.model_root, variant="ref2va", device=device,
                                           parallel_context=context, rank=rank, world_size=world,
                                           defer_transformer=True, defer_text_encoder=True)
            transformer = pipe.load_transformer()
            weights.apply_generator(transformer)
            del weights
            def progress(step, steps):
                print(f"Full clip: Euler step {step}/{steps}", flush=True)
            result = denoise_latents(transformer, clean, shared, geom, device, context,
                                     sigma=sigma, steps=args.steps, seed=args.seed,
                                     on_progress=progress if rank == 0 else None)
            del pipe, transformer, clean, shared
            free_cached_memory()
            if rank == 0:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                print("Decoding the full sequence", flush=True)
            decode_output(args.model_root, result, media, args.output, device=device, context=context)
            dist.barrier()
            if rank == 0:
                print(f"Saved {args.output}", flush=True)
    finally:
        dist.destroy_process_group()
