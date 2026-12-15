"""TaoMate-RefVSR: full-clip restoration with H3 Ref2VA and a paired RAW adapter / upsampler."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def dimensions(value):
    try:
        width, height = (int(part) for part in value.lower().split("x"))
        if min(width, height) <= 0 or width % 2 or height % 2:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Use two positive even dimensions, e.g. 1440x2560.")
    return width, height


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source video")
    parser.add_argument("--output", required=True, type=Path, help="New output MP4")
    parser.add_argument("--model-root", required=True, type=Path, help="MiniMax-H3 directory containing Ref2VA/")
    parser.add_argument("--weights", required=True, type=Path, help="Directory containing config.json, adapter shards and upsampler.safetensors")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="Restoration prompt")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text prompt")
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Static reference image, repeat in prompt order")
    parser.add_argument("--hd-reference", type=Path, help="Matching high-resolution opening frame, when available")
    parser.add_argument("--scale", type=int, default=2, choices=(2, 3, 4), help="Spatial latent upscale factor (default: 2)")
    parser.add_argument("--size", type=dimensions, help="Final center crop in pixels, e.g. 1440x2560")
    parser.add_argument("--steps", type=int, choices=(1, 2), default=2, help="Full-video Euler steps (default: 2)")
    parser.add_argument("--sigma", type=float, default=0.5, help="Initial noise strength (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--low-vram", action="store_true",
                        help="Stream Qwen and H3 transformer blocks from CPU on a single GPU")
    parser.add_argument("--tp", type=int, help="Tensor parallel ranks (default: 4, or 1 with --low-vram)")
    parser.add_argument("--ulysses", type=int, help="Sequence parallel ranks per TP group (default: 2, or 1 with --low-vram)")
    parser.add_argument("--work-dir", type=Path, help="Parent directory for temporary decoded media")
    args = parser.parse_args(argv)
    defaults = (1, 1) if args.low_vram else (4, 2)
    if args.tp is None:
        args.tp = defaults[0]
    if args.ulysses is None:
        args.ulysses = defaults[1]
    if args.low_vram and (args.tp, args.ulysses) != (1, 1):
        parser.error("--low-vram requires --tp 1 --ulysses 1.")
    if (args.sigma is not None and not 0 < args.sigma <= 1) or min(args.tp, args.ulysses) < 1:
        parser.error("Choose 0 < sigma <= 1 and positive parallel group sizes.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must name an MP4 file.")
    if args.prompt_file:
        args.prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not args.prompt.strip():
        parser.error("Provide a non-empty prompt.")
    config_path = args.weights / "config.json"
    if not config_path.is_file():
        parser.error(f"File not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    adapters = config.get("adapter_files", [config.get("adapter_file", "adapter.safetensors")])
    paths = [args.input, *(args.weights / name for name in adapters),
             args.weights / "upsampler.safetensors", *args.ref]
    if args.hd_reference is not None:
        paths.append(args.hd_reference)
    for path in paths:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.model_root.name == "Ref2VA":
        args.model_root = args.model_root.parent
    if not (args.model_root / "Ref2VA").is_dir():
        parser.error("--model-root must contain Ref2VA/.")
    world = args.tp * args.ulysses
    if world > 1 and "LOCAL_RANK" not in os.environ:
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        f"--nproc-per-node={world}", "--module", "h3vsr.cli", *argv], check=True)
        return
    if world == 1 and "LOCAL_RANK" in os.environ and os.getenv("WORLD_SIZE", "1") != "1":
        parser.error("A single-GPU job cannot run under a multi-process launcher.")
    # Set the allocator before importing PyTorch in this process.
    if args.low_vram and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    from .pipeline import restore
    restore(args)


if __name__ == "__main__":
    main()
