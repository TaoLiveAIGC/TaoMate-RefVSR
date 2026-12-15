"""Run the same full-clip runner as the CLI in a separate CUDA process."""

from collections import deque
from io import BytesIO
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image
import torch


ROOT = Path(__file__).resolve().parent


def _video_file(video, directory):
    # LoadVideo can be passed through without decoding/re-encoding. A lazy
    # TrimVideo or CropVideo may point to the same file as the original.
    if (hasattr(video, "get_active_trim_window") and not any(video.get_active_trim_window())
            and getattr(video, "get_active_crop_rect", lambda: None)() is None):
        from comfy_api.latest import InputImpl
        if isinstance(video, InputImpl.VideoFromFile):
            source = video.get_stream_source()
            if isinstance(source, str) and Path(source).is_file():
                return Path(source).resolve()
    path = directory / "input.mp4"
    video.save_to(str(path))
    return path


def _save_image(image, path):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError(f"{path.stem} requires a single RGB image. Connect separate Load Image nodes.")
    pixels = image[0, ..., :3].detach().cpu().float().clamp(0, 1).mul_(255).round_()
    Image.fromarray(pixels.to(torch.uint8).numpy()).save(path, compress_level=1)


def _worker_env(device, profile):
    env = os.environ.copy()
    # Pick the same physical device even with a reordered CUDA_VISIBLE_DEVICES.
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[index].strip() if visible else str(index)
    # torchrun starts here, so mirror the CLI allocator default before CUDA init.
    if profile == "balanced" and "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _stage_progress(steps):
    from comfy.utils import ProgressBar

    # Count milestones, not elapsed time. Ignore other worker logs and retries.
    markers = (
        "Preparing source video", "Encoding video", "Loading the text encoder",
        "Upscaling the full video", "Loading the H3 backbone", "[rank 0] DiT and adapter loading:",
        *(f"Full clip: Euler step {i}/{steps}" for i in range(1, steps + 1)),
        "Decoding the full sequence", "Saved ",
    )
    bar = ProgressBar(len(markers))
    current = 0

    def update(line):
        nonlocal current
        for i in range(current, len(markers)):
            if line.startswith(markers[i]):
                current = i + 1
                bar.update_absolute(current)
                break

    return update


def _run(command, directory, env, check_interrupt, steps):
    # Use a file instead of blocking on a pipe while the model is loading.
    log = directory / "worker.log"
    tail = deque(maxlen=24)
    update = _stage_progress(steps)
    with log.open("wb") as output, log.open(encoding="utf-8", errors="replace") as reader:
        process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True,
                                   stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            while True:
                check_interrupt()
                done = process.poll() is not None
                for line in reader:
                    print(line, end="", flush=True)
                    tail.append(line)
                    update(line.strip())
                if done:
                    break
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                # torchrun handles SIGTERM and tears down its rank and FFmpeg.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    if process.returncode:
        raise RuntimeError(f"TaoMate-RefVSR exited with code {process.returncode}. "
                           "See the ComfyUI console for the full error.\n" + "".join(tail))


class TaoMateRefVSR:
    CATEGORY = "video/upscaling"
    FUNCTION = "restore"
    RETURN_TYPES = ("VIDEO",)
    DESCRIPTION = "Restore the entire clip at 24 fps. Connect references in prompt order, starting at 1."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VIDEO",),
                "prompt": ("STRING", {"multiline": True, "default": "Restore natural detail and preserve motion."}),
                "scale": ("INT", {"default": 3, "min": 2, "max": 4}),
                "size": ("STRING", {"default": "", "tooltip": "Optional center crop, e.g. 2560x1440. Leave empty for input × scale."}),
                "steps": ("INT", {"default": 2, "min": 1, "max": 2}),
                "sigma": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**53 - 1, "control_after_generate": True}),
                "profile": (["balanced", "standard"], {
                    "default": "balanced",
                    "tooltip": "Both profiles use one GPU. Balanced reduces VRAM use. Standard requires a high-memory GPU.",
                }),
            },
            "optional": {
                **{f"reference_{i}": ("IMAGE", {"tooltip": f"Single image for <Picture {i}>."}) for i in range(1, 5)},
                "hd_reference": ("IMAGE", {"tooltip": "Only for a matching high-resolution opening frame."}),
            },
        }

    def restore(self, video, prompt, scale, size, steps, sigma, seed, profile,
                reference_1=None, reference_2=None, reference_3=None, reference_4=None, hd_reference=None):
        import folder_paths
        import comfy.model_management as mm
        from comfy_api.latest import InputImpl

        if not prompt.strip():
            raise ValueError("Enter a restoration prompt.")
        if profile not in ("balanced", "standard"):
            raise ValueError(f"Unknown profile: {profile}")
        models = Path(folder_paths.models_dir)
        base = Path(os.getenv("TAOMATE_MODEL_ROOT", models / "MiniMax-H3")).expanduser().resolve()
        weights = Path(os.getenv("TAOMATE_WEIGHTS", models / "TaoMate-RefVSR")).expanduser().resolve()
        python = os.getenv("TAOMATE_PYTHON") or sys.executable
        temp = Path(folder_paths.get_temp_directory()).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="taomate-", dir=temp) as tmp:
            directory = Path(tmp)
            source = _video_file(video, directory)
            output = directory / "restored.mp4"
            text = directory / "prompt.txt"
            text.write_text(prompt.strip(), encoding="utf-8")
            command = [python, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
                       str(ROOT / "infer.py"), "--tp", "1", "--ulysses", "1",
                       "--model-root", str(base), "--weights", str(weights), "--work-dir", tmp,
                       "--input", str(source), "--output", str(output), "--prompt-file", str(text),
                       "--scale", str(scale), "--steps", str(steps), "--sigma", str(sigma), "--seed", str(seed)]
            if profile == "balanced":
                command.append("--low-vram")
            if size.strip():
                command.extend(["--size", size.strip()])
            refs = (reference_1, reference_2, reference_3, reference_4)
            for i, ref in enumerate(refs, 1):
                if ref is not None:
                    if i > 1 and refs[i-2] is None:
                        raise ValueError("Connect references consecutively starting at reference_1.")
                    path = directory / f"reference_{i}.png"
                    _save_image(ref, path)
                    command.extend(["--ref", str(path)])
            if hd_reference is not None:
                path = directory / "hd_reference.png"
                _save_image(hd_reference, path)
                command.extend(["--hd-reference", str(path)])
            device = mm.get_torch_device()
            if device.type == "cuda":
                mm.free_memory(float("inf"), device)
                mm.soft_empty_cache()
            _run(command, directory, _worker_env(device, profile), mm.throw_exception_if_processing_interrupted, steps)
            # Preserve the compressed MP4 for downstream nodes, including cached
            # and trimmed videos, without retaining a 2K float tensor or temp files.
            return (InputImpl.VideoFromFile(BytesIO(output.read_bytes())),)
