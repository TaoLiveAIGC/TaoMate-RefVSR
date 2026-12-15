"""Offline single-GPU preflight. Only --run submits the unmodified Tea example.

Use the same shell and interpreter as ComfyUI. TAOMATE_PYTHON, if set, selects
the inference environment. The server must use the same model paths and worker.
"""
import argparse
from contextlib import closing
from fractions import Fraction
import hashlib
from http.client import HTTPConnection
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlencode


ROOT = Path(__file__).absolute().parents[1]
TEA_GRAPH = "97dd3d9987e13df26a7138d7d75fff58bcdb40c3afe85819f3cda7bb18ac01e6"
TEA_INPUTS = {
    "A_input.mp4": "b9c633ed594b1b3d89a6bbdeed72bca76809b43c13456a755e75493980b47e28",
    "A_ref1.png": "86e65efd05e633b013d38c72e1df16ddf4ec425cd171246cbd20b0d134c61303",
    "A_ref2.png": "217df8fabaec7d056aa4b4093b636eec9d28923e458fda98120dddbedefd77f2",
}


class CheckError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise CheckError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def weights(models):
    from safetensors import safe_open

    pair = Path(os.getenv("TAOMATE_WEIGHTS", models / "TaoMate-RefVSR")).expanduser()
    cfg = read_json(pair / "config.json")
    require(cfg.get("base_variant") == "Ref2VA" and cfg.get("generator_weights") == "raw"
            and cfg.get("base_revision") == "12253298adb81e36757eabebb81d2ba1c0cc70cc"
            and cfg.get("upsampler_file") == "upsampler.safetensors"
            and cfg.get("lora_rank") == cfg.get("lora_alpha") == 128
            and cfg.get("adapter_file") == "adapter.safetensors" and "adapter_files" not in cfg,
            "Use the published 1550-raw config.json.")
    for name, count in (("adapter", 416), ("upsampler", 326)):
        with safe_open(pair / f"{name}.safetensors", framework="pt", device="cpu") as f:
            require((f.metadata() or {}).get("release") == "1550-raw" and len(f.keys()) == count
                    and all(f.get_slice(key).get_dtype() == "F32" for key in f.keys()),
                    f"Expected release=1550-raw and {count} FP32 tensors in {name}.safetensors.")
    print("Adapter + upsampler headers: 1550-raw")

    base = Path(os.getenv("TAOMATE_MODEL_ROOT", models / "MiniMax-H3")).expanduser()
    h3 = base if base.name == "Ref2VA" else base / "Ref2VA"
    for kind in ("audio", "video"):
        folder = h3 / f"{kind}_vae"
        cfg = read_json(folder / "config.json")
        require((folder / f"minimax_h3_{kind}_vae.py").is_file(), f"Missing bundled {kind} VAE code.")
        source = folder / cfg["source_path"] if kind == "video" else folder
        aux = ["config.json"] if kind == "video" else [cfg["source_config_path"], cfg["source_metadata_path"]]
        require(all((source / file).is_file() for file in aux), f"Incomplete {kind} VAE config.")
        with safe_open(source / cfg["source_safetensors_path"], framework="pt", device="cpu"):
            pass
    for name in ("text_encoder", "transformer"):
        folder = h3 / name
        read_json(folder / "config.json")
        index = list(folder.glob("*.safetensors.index.json"))
        require(len(index) == 1 or (not index and name == "transformer"), f"Check {name} shard index.")
        files = ({folder / file for file in read_json(index[0])["weight_map"].values()}
                 if index else set(folder.glob("*.safetensors")))
        require(files, f"Missing {name} weights.")
        for file in files:
            with safe_open(file, framework="pt", device="cpu"):
                pass
    from transformers import AutoProcessor, AutoTokenizer
    AutoTokenizer.from_pretrained(str(h3 / "tokenizer"), local_files_only=True)
    AutoProcessor.from_pretrained(str(h3 / "processor"), local_files_only=True)
    print("Ref2VA: local tokenizer, processor, VAE paths and model headers checked.")


def worker(models):
    # A separate process releases the checker's CUDA context before ComfyUI runs.
    sys.path.insert(0, str(ROOT))
    require(sys.version_info >= (3, 10), "Use Python 3.10 or newer.")
    from packaging.requirements import Requirement
    specs = ("torch>=2.9,<3 torchvision>=0.24,<1 torchaudio>=2.9,<3 transformers==4.57.6 "
             "diffusers==0.35.2 huggingface-hub>=0.34,<1 safetensors>=0.4.5 einops>=0.8 "
             "numpy>=1.24,<3 Pillow>=10 av>=14 PyYAML>=6")
    issues = []
    for req in map(Requirement, specs.split()):
        try:
            actual = metadata.version(req.name)
            if actual not in req.specifier:
                issues.append(f"{req} (found {actual})")
        except metadata.PackageNotFoundError:
            issues.append(f"{req} (missing)")
    require(not issues, "Check worker dependencies: " + ", ".join(issues))
    import torch
    for module in ("torchvision", "torchaudio", "av", "yaml", "diffusers", "h3vsr.pipeline"):
        import_module(module)
    require(all(hasattr(torch.distributed, key) for key in ("group", "ReduceOp")),
            "The H3 VAE imports torch.distributed.group and ReduceOp.")
    print(f"{platform.system()} | Python {platform.python_version()} | torch {torch.__version__} "
          f"| transformers {metadata.version('transformers')} | diffusers {metadata.version('diffusers')}")
    require(torch.version.cuda and torch.cuda.is_available(), "The worker needs NVIDIA CUDA PyTorch.")
    require(torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 support is required.")
    free, total = torch.cuda.mem_get_info()
    print(f"Worker default GPU: {torch.cuda.get_device_name()} | CUDA {torch.version.cuda} "
          f"| {free / 2**30:.2f} of {total / 2**30:.2f} GiB free")
    weights(models)


def command(*args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(result.returncode == 0, f"{args[0]} failed. Check installation and media.")
    return result.stdout.decode("utf-8", errors="replace")


def check_video(path):
    command("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-")
    streams = json.loads(command("ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                 "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
                                 "-of", "json", str(path)))["streams"]
    require(len(streams) == 1, "Expected one video stream and no audio.")
    stream = streams[0]
    require(stream["codec_name"] == "h264" and (stream["width"], stream["height"]) == (2560, 1440)
            and Fraction(stream["avg_frame_rate"]) == 24 and int(stream["nb_read_frames"]) == 121,
            "Unexpected Tea output. Expected H.264, 2560x1440, 24 fps, 121 frames.")
    print("Full decode passed: H.264, 2560x1440, 24 fps, 121 frames, silent.")


def api(port, endpoint, prompt=None, target=None):
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
        if prompt is None:
            conn.request("GET", endpoint)
        else:
            conn.request("POST", endpoint, json.dumps({"prompt": prompt}).encode(),
                         {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            require(response.status == 200, f"ComfyUI HTTP {response.status}. Check the local server.")
            if target is not None:
                with target.open("wb") as out:
                    shutil.copyfileobj(response, out)
            elif endpoint.startswith("/view?"):
                return response.read()
            else:
                return json.load(response)


def run(port, prompt):
    stats = api(port, "/system_stats")
    require(stats["devices"][0]["type"] == "cuda", "ComfyUI must select an NVIDIA GPU.")
    print(f"ComfyUI {stats['system']['comfyui_version']} | {stats['devices'][0]['name']}")
    require("TaoMateRefVSR" in api(port, "/object_info/TaoMateRefVSR"), "Node unavailable.")
    start = time.monotonic()
    job = api(port, "/prompt", prompt)["prompt_id"]
    print(f"Submitted Tea (balanced), prompt ID {job}", flush=True)
    while True:
        item = api(port, f"/history/{job}").get(job)
        if item:
            break
        require(time.monotonic() - start < 10800, "Stopped waiting after 3 hours. Check the queue.")
        time.sleep(3)
    status = item["status"]
    require(status["status_str"] == "success" and status["completed"], "See ComfyUI for the job error.")
    cached = any(event == "execution_cached" and "4" in info["nodes"] for event, info in status["messages"])
    print(f"Queue + execution: {time.monotonic() - start:.1f}s | TaoMate cache hit: {cached}")
    file = item["outputs"]["5"]["images"][0]
    require(file["type"] == "output" and file["filename"].endswith(".mp4"), "Expected saved MP4.")
    print(f"Saved under ComfyUI output: {file['subfolder']}/{file['filename']}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "tea.mp4"
        api(port, "/view?" + urlencode(file), target=local)
        check_video(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, default=ROOT.parent.parent,
                        help="ComfyUI root or Windows portable directory")
    parser.add_argument("--workflow", type=Path, help="Original Tea_API.json from the separate example")
    parser.add_argument("--port", type=int, default=8188, help="Local ComfyUI port for --run")
    parser.add_argument("--run", action="store_true", help="Submit one Tea job and check its saved video")
    args = parser.parse_args()
    if args.run and not args.workflow:
        parser.error("--run requires --workflow PATH/Tea_API.json")
    root = args.comfy_root.expanduser().absolute()
    if (root / "ComfyUI/main.py").is_file():
        root = root / "ComfyUI"
    require((root / "main.py").is_file(), "Set --comfy-root to your ComfyUI directory.")
    print(command("ffmpeg", "-version").splitlines()[0].split(" Copyright")[0], flush=True)
    command("ffprobe", "-version")
    require("libx264" in command("ffmpeg", "-hide_banner", "-encoders"), "FFmpeg needs libx264.")
    if args.workflow:
        prompt = read_json(args.workflow)
        graph = json.dumps(prompt, sort_keys=True, separators=(",", ":")).encode()
        require(hashlib.sha256(graph).hexdigest() == TEA_GRAPH, "Use the original Tea_API.json.")
        for name, digest in TEA_INPUTS.items():
            data = (api(args.port, f"/view?type=input&filename={name}") if args.run
                    else (root / "input" / name).read_bytes())
            require(hashlib.sha256(data).hexdigest() == digest,
                    f"Check ComfyUI/input/{name} against the original example.")
        print("Tea graph and all three input hashes match.", flush=True)
    python = os.getenv("TAOMATE_PYTHON") or sys.executable
    result = subprocess.run([python, "-B", str(Path(__file__).absolute()), "--worker", str(root / "models")])
    require(result.returncode == 0, "Worker preflight failed. Check TAOMATE_PYTHON and the model paths.")
    print("Local preflight passed.", flush=True)
    if args.run:
        run(args.port, prompt)
    else:
        print("No job submitted. Use --workflow PATH/Tea_API.json --run to verify inference.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--worker":
            worker(Path(sys.argv[2]))
        else:
            main()
    except (FileNotFoundError, PermissionError) as exc:
        sys.exit(f"Cannot access {Path(exc.filename).name if exc.filename else 'file'}. Check local paths.")
    except CheckError as exc:
        sys.exit(str(exc))
    except ConnectionError:
        sys.exit("Cannot connect to the local ComfyUI server. Check --port.")
    except ImportError as exc:
        sys.exit(f"Worker import failed ({exc.name}). Check TAOMATE_PYTHON and its dependencies.")
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: check worker imports, local files and ComfyUI settings.")
