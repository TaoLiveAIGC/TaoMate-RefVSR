"""Single-GPU or single-node distributed video restoration."""
import gc
import os
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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


def _stage_reporter(device, rank):
    """Measure completed stages on rank zero, including memory held over from prior stages."""
    start = perf_counter()

    def report(stage):
        nonlocal start
        if rank != 0:
            return
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        allocated = torch.cuda.max_memory_allocated(device) / 2**30
        reserved = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"[rank 0] {stage}: {elapsed:.2f}s, CUDA peak allocated {allocated:.2f} GiB, "
              f"reserved {reserved:.2f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()

    return report


def restore(args):
    world = args.tp * args.ulysses
    if world == 1:
        rank = local_rank = 0
    else:
        rank, local_rank = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK"))
        if int(os.environ["WORLD_SIZE"]) != world or int(os.environ["LOCAL_WORLD_SIZE"]) != world:
            raise ValueError("Use one node with TP × Ulysses CUDA devices.")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    try:
        context = parallel_groups(args.tp, args.ulysses, rank) if world > 1 else ParallelContext()
        report = _stage_reporter(device, rank)
        with ExitStack() as stack, use_parallel_context(context):
            directory = [None]
            if rank == 0:
                if args.work_dir:
                    args.work_dir.mkdir(parents=True, exist_ok=True)
                directory[0] = stack.enter_context(TemporaryDirectory(prefix="h3vsr-", dir=args.work_dir))
                print("Preparing source video and audio", flush=True)
                prepare_media(args.input, work_dir=Path(directory[0]), scale=args.scale, output_wh=args.size)
            if world > 1:
                dist.broadcast_object_list(directory, src=0, device=device)
            stack.enter_context(torch.inference_mode())
            media = PreparedMedia.load(Path(directory[0]))
            report("Prepare media")
            sigma = args.sigma
            if rank == 0:
                print("Encoding video, text and ordered references", flush=True)
                print("Input frames:", media.frame_count, "HD prefix frames:", 5 if args.hd_reference else 0, flush=True)
            shared = encode_conditions(args.model_root, media, args.prompt, args.ref, args.hd_reference,
                                       device=device, seed=args.seed, context=context,
                                       on_stage_end=report, low_vram=args.low_vram)
            free_cached_memory()
            report("Qwen prompt encoding")
            geom = media.geometry
            target = tuple(geom[key] for key in ("video_latent_t", "video_latent_h", "video_latent_w"))
            weights = load_weights(args.weights)
            config = read_component_config(partition_root(args.model_root, "ref2va") / "video_vae")
            if rank == 0:
                print("Upscaling the full video latent", flush=True)
            clean = upscale_latents(shared.pop("lr_native"), target, weights.upscaler_state, config, device)
            free_cached_memory()
            report("Latent upsampling")
            if rank == 0:
                print("Loading the H3 backbone and RAW adapter", flush=True)
            pipe = MiniMaxH3NativePipeline(model_root=args.model_root, variant="ref2va", device=device,
                                           parallel_context=context, rank=rank, world_size=world,
                                           defer_transformer=True, defer_text_encoder=True)
            transformer = pipe.load_transformer(stream_blocks=args.low_vram)
            weights.apply_generator(transformer)
            del weights
            report("DiT and adapter loading")

            def progress(step, steps):
                report(f"Denoise {step}/{steps}")
                print(f"Full clip: Euler step {step}/{steps}", flush=True)
            result = denoise_latents(transformer, clean, shared, geom, device, context,
                                     sigma=sigma, steps=args.steps, seed=args.seed,
                                     on_progress=progress if rank == 0 else None)
            del pipe, transformer, clean, shared
            free_cached_memory()
            if rank == 0:
                # The last step's report reset its high-water mark with the
                # DiT still resident. Measure decoding after it is released.
                torch.cuda.reset_peak_memory_stats(device)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                print("Decoding the full sequence", flush=True)
            decode_output(args.model_root, result, media, args.output, device=device, context=context)
            if world > 1:
                dist.barrier()
            report("Video decode and export")
            if rank == 0:
                print(f"Saved {args.output}", flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()
