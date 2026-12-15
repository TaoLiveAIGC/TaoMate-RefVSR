<div align="center">

# TaoMate-RefVSR

### Reference-Based Two-Step Video Super-Resolution

**Authors**<br>
[Xinyang Li](mailto:lyon.lxy@taobao.com), [Zeran Xu](mailto:xuzeran.xzr@taobao.com), Bihan Li, Qiaonan Li, Qijun Gan, Chenwei Zhang, [Meiguang Jin](mailto:meiguang.jmg@taobao.com), Junfeng Ma

**Email** · [lyon.lxy@taobao.com](mailto:lyon.lxy@taobao.com) · [xuzeran.xzr@taobao.com](mailto:xuzeran.xzr@taobao.com) · [meiguang.jmg@taobao.com](mailto:meiguang.jmg@taobao.com)

**Draft cheaply at 480p, pick the best take, and upscale directly to 2K in two steps.**<br>
Built on **H3-Ref2VA** by the [TaoLiveAIGC Team](https://github.com/TaoLiveAIGC) (Taobao & Tmall Group).

[![Project Page & Demos](https://img.shields.io/badge/Project%20Page-Interactive%20Demos-blue)](https://taoliveaigc.github.io/TaoMate-RefVSR/)
[![Model Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR)
[![Online Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Online%20Demo-HF%20Space-2ea043)](https://huggingface.co/spaces/hugging-apps/taomate-refvsr)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Single_GPU-187968)](#comfyui)
[![Baseline Comparisons](https://img.shields.io/badge/Comparisons-vs%20NVlabs%20%26%20MiniMax-153c30)](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons)
[![arXiv: Coming soon](https://img.shields.io/badge/arXiv-Coming%20soon-red)](#paper-arxiv)

[![TaoMate-RefVSR overview](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/teaser/teaser-research-desktop.jpg)](https://taoliveaigc.github.io/TaoMate-RefVSR/)

</div>

## News

- **December 15, 2026:** Added **4-way interactive baseline comparisons** against [NVlabs Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) and [MiniMax H3 Official 2K](https://platform.minimax.cn/docs/api-reference/video-generation-v2-regeneration) on the [project page](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons), and linked the live single-GPU [Hugging Face Space demo](https://huggingface.co/spaces/hugging-apps/taomate-refvsr) (hosted by `hugging-apps`).
- **December 10, 2026:** Released full-clip inference code and the **TaoMate-RefVSR adapter + paired latent upsampler** on [Hugging Face](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR).
- **December 4, 2026:** Updated the effect demos and released the [interactive project page](https://taoliveaigc.github.io/TaoMate-RefVSR/).

## Try Online (Zero Setup)

Want to test TaoMate-RefVSR without downloading weights or setting up multi-GPU hardware? Try the live single-GPU Gradio demo hosted on Hugging Face Spaces:

👉 **[Launch TaoMate-RefVSR on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/taomate-refvsr)** *(community/HF-hosted ZeroGPU demo running our native `h3vsr` inference code)*.

## Overview

TaoMate-RefVSR uses optional reference images to guide **two-step video super-resolution directly to 2K**. Instead of paying for repeated high-resolution video generations during prompt/motion iteration, creators can draft at low resolution (e.g., 480p), select the best clip, and recover fine product lettering, serial numbers, logos, and material textures from their original high-resolution reference photos in **2 Euler steps**.

A learned 3D latent upsampler restores spatial resolution directly in latent space, followed by a RAW generator LoRA adapter on the **H3-Ref2VA** backbone. Our latent upsampler is based on **[LBH-123-AI's 3D latent upsampler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)**, adapted for TaoMate-RefVSR and released with its paired generator adapter. See [third-party notices](THIRD_PARTY_NOTICES.md) for the architectural adaptations and MIT attribution.

The public runner processes the **entire input clip in each denoising step**. It does not split generation into three-second windows, carry generated frames between windows, or truncate the input to a fixed duration. Native VAE alignment padding is removed from the final video. Longer clips require more GPU memory; there is no automatic windowed fallback.

## Baseline Comparisons

Starting from the exact same 480p source clips, we compare TaoMate-RefVSR against the open-source reference-free baseline (**NVlabs Open-H3-Regenerate-2K-IC**) and the closed commercial service (**MiniMax H3 Official 2K Regeneration**):

| Method | Availability | Steps | Input Handling (480p source) | Reference Images |
| --- | --- | --- | --- | --- |
| [NVlabs Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) | Open weights | 3 (`up3`) | Scaled & cropped to 1344×768 | Not supported (video + prompt) |
| [MiniMax H3 Official 2K](https://platform.minimax.cn/docs/api-reference/video-generation-v2-regeneration) | Closed API | API managed | Adapted & padded to 1344×768 | Supported (multi-ref + prompt) |
| **TaoMate-RefVSR (Ours)** | **Open code + weights** | **2 (Euler)** | **Direct 480p → 2K (3× scale)** | **Supported (multi-ref + optional HD prefix)** |

[![Baseline comparison matrix: Input 480p vs NVlabs Open-H3 IC vs MiniMax H3 Official vs TaoMate-RefVSR](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/teaser/comparison-baselines-en.jpg)](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons)

> **Interactive 4-way videos & wipe sliders:** Explore all 5 synchronized comparison clips (Tea Tin, Egret Embroidery, Meadow Mail, Tidal Watch, Dual Ink Bottles) with their 4K references on the **[project page](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons)**.
>
> **Protocol & checkpoint note:** All three 2K outputs are 2560 × 1440 from the same 24 fps 480p source clips (synchronized on frames 0–120). Methods differ in prompts, reference-image conditioning, preprocessing, and encoding. The TaoMate-RefVSR samples shown above use experimental checkpoint `step2900_raw` (2 steps, σ = 0.5, seed 42); outputs from the public Hugging Face release checkpoint may differ slightly.

## Demos

Visit the [interactive gallery](https://taoliveaigc.github.io/TaoMate-RefVSR/#collection) to browse 29 categorized demos (Text Restoration, 2K Super-Resolution, Long-Video Super-Resolution) with interactive wipe sliders and frame-by-frame stepping.

- **[`main`](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/main):** inference code and documentation.
- **[`demo`](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/demo):** project website, baseline comparisons, images, and fonts, served by GitHub Pages.
- **[Demo videos](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/releases/tag/demo-2026-12-04):** original-quality MP4 files hosted in this repository's GitHub Releases.

## Installation

Use Linux, Python 3.10+, NVIDIA GPUs, and a CUDA-enabled PyTorch installation. Install **FFmpeg and FFprobe** and make both available on `PATH`.

```bash
git clone --branch comfyui --single-branch https://github.com/TaoLiveAIGC/TaoMate-RefVSR.git
cd TaoMate-RefVSR
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

The CLI defaults to **8 GPUs** (`--tp 4 --ulysses 2`). For a single GPU, add `--low-vram` to either example below. This selects `--tp 1 --ulysses 1` and streams model blocks from host memory. For resident weights, set tensor parallelism (`--tp`) and sequence parallelism (`--ulysses`) explicitly so their product matches the GPU count. The [ComfyUI node](#comfyui) always uses one GPU. Single-GPU jobs run directly in Python and skip NCCL process-group initialization. Multi-GPU jobs still use torchrun and NCCL.

## Model Weights

| Component | Download | Local location |
| --- | --- | --- |
| H3-Ref2VA backbone, text encoder, video/audio VAEs | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | `weights/MiniMax-H3/Ref2VA/` |
| TaoMate-RefVSR adapter | [Download](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/adapter.safetensors) | `weights/TaoMate-RefVSR/adapter.safetensors` |
| Paired latent upsampler | [Download](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/upsampler.safetensors) | `weights/TaoMate-RefVSR/upsampler.safetensors` |
| Release configuration | [config.json](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/resolve/main/config.json) | `weights/TaoMate-RefVSR/config.json` |

```bash
# Obtain the base components directly from their original publisher.
hf download MiniMaxAI/MiniMax-H3 \
  --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
  --include 'Ref2VA/*' --local-dir weights/MiniMax-H3

# Download our adapter, paired upsampler, and configuration from Hugging Face.
hf download TaoLiveAIGC/TaoMate-RefVSR \
  --revision 06dffdc041ee5db9aa867caa725a4ac5a6c92b70 \
  --include adapter.safetensors upsampler.safetensors config.json \
  --local-dir weights/TaoMate-RefVSR
```

The adapter and upsampler are released as a matched pair and retain their original FP32 tensors. Hugging Face provides the adapter as one complete file. The generator uses **RAW, not EMA**, weights with LoRA rank/alpha 128. The base model is not bundled. No training code, optimizer state, or datasets are included.

## ComfyUI

**[Download the tea example · 18 MB](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip)** · [See the public 1550-raw result at frame 24](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/comparison.jpg)

Follow the box as it turns. The example includes an AI-generated 480p clip, two reference images, a prompt containing the label text, and two workflows. The front image also guides the first frame. The ZIP contains no weights.

[Download the visual workflow](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/comfyui/workflows/taomate_refvsr.json) · [View the workflow](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/blob/comfyui/workflows/taomate_refvsr.json) · [API prompt](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/blob/comfyui/workflows/taomate_refvsr_api.json) · [Download the node ZIP](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/archive/refs/heads/comfyui.zip)

**Already have the public weights?** Reuse the same adapter and upsampler. Both files have the safetensors metadata tag `release=1550-raw`. The ComfyUI integration and both memory profiles use this existing release.

The repository doubles as a ComfyUI custom node. The example connects **Load Video** and two **Load Image** nodes to **TaoMate-RefVSR**, followed by **Save Video**. It uses ComfyUI's built-in `VIDEO` and `IMAGE` types. No additional node packs are required.

### Install

**Using ComfyUI Manager?** If you installed `taomate-refvsr` by `zivkidd1` from the Registry, skip the Git clone below. Use the actual folder name in every command, usually `custom_nodes/taomate-refvsr` in lowercase. Keep just one copy of the node.

The node still requires the inference worker, FFmpeg, FFprobe and model files. Step 2 installs the worker dependencies in a separate environment so that ComfyUI can keep its existing packages. The visual workflow ships with the node. The API workflow is available separately on GitHub.

1. Use a recent ComfyUI on Linux with an NVIDIA GPU that supports native BF16. Install the **comfyui** branch from the ComfyUI directory. If you already have this branch, link that checkout instead. If you use the ZIP, extract it and rename its top-level folder to `TaoMate-RefVSR` under `custom_nodes`.

```bash
git clone --branch comfyui --single-branch https://github.com/TaoLiveAIGC/TaoMate-RefVSR.git custom_nodes/TaoMate-RefVSR
```

2. Install the inference dependencies in a separate environment to keep the pinned Transformers and Diffusers versions independent of other custom nodes. Use a CUDA-enabled PyTorch build supported by your card. Install FFmpeg and FFprobe on your path.

```bash
# From the ComfyUI root, with the ComfyUI Python environment active
python3 -m venv .venv-taomate
.venv-taomate/bin/python -m pip install -U pip
.venv-taomate/bin/python -m pip install -e ./custom_nodes/TaoMate-RefVSR
export TAOMATE_PYTHON="$PWD/.venv-taomate/bin/python"
```

3. Download the [model weights](#model-weights) under `ComfyUI/models/` in place of `weights/`. Reuse existing folders by setting the two variables shown below. The H3 path must contain the original `Ref2VA/` directory, including the model-provided VAE code. Use the pinned upstream revision. The runner uses the original adapter and upsampler together and cannot load a converted single-file ComfyUI diffusion checkpoint.

```bash
# Defaults. Change these paths to reuse local weights.
export TAOMATE_MODEL_ROOT="$PWD/models/MiniMax-H3"
export TAOMATE_WEIGHTS="$PWD/models/TaoMate-RefVSR"
python main.py --disable-cuda-malloc --disable-dynamic-vram
```

Set the variables in the shell or launcher that starts ComfyUI. If both environments already use compatible packages, omit `TAOMATE_PYTHON` to run the worker with the ComfyUI interpreter. The flags above reproduce the tested allocator configuration. Allow local GPU memory to be released before starting another large job.

### Check or complete local weights

Run this optional check from the ComfyUI folder before downloading anything. If you already have the original Ref2VA directory and RefVSR weights, set the two paths above first. Use your worker Python in place of `"$TAOMATE_PYTHON"` if the variable is unset.

```bash
"$TAOMATE_PYTHON" custom_nodes/TaoMate-RefVSR/tools/prepare_weights.py
```

The default check works offline. It lists missing files, size conflicts and available space, and returns exit code 1 when files are missing or conflict. Add `--verify` to hash existing large weights too.

| Optional argument | Files fetched after confirmation | Size from scratch |
|---|---|---:|
| `--download refvsr` | Missing public 1550-raw weights and configuration | 3.86 GB |
| `--download h3` | Missing original MiniMax Ref2VA components, including VAE code | 144.05 GB |

Choose one group at a time. Review the source revision and type the group name to proceed. The tool verifies each downloaded file, requires a filesystem that supports hard links, and leaves existing files intact. Allow extra space for caches and outputs.

### Check a single-GPU installation

From the ComfyUI directory, run the [preflight](tools/verify_single_gpu.py) in the same environment as the server. It checks the worker dependencies, CUDA, native BF16, FFmpeg with libx264, FFprobe, local H3 files and the public adapter and upsampler headers. It does not start inference or measure how much memory a given video will need.

```bash
python custom_nodes/TaoMate-RefVSR/tools/verify_single_gpu.py --comfy-root .
```

**Windows Portable is experimental.** Windows CUDA inference and cancellation still need a hardware test. The single-GPU path handles UTF-8 paths, isolated Python imports and worker cleanup. The H3 VAEs still import PyTorch distributed types. Use a CUDA-enabled PyTorch build that provides them. If the Portable Python lacks the inference dependencies, set `TAOMATE_PYTHON` to an absolute path to a separate CUDA Python interpreter with this project installed. Use the same environment variables when launching ComfyUI. Run this offline check in PowerShell from the Portable root.

```powershell
.\python_embeded\python.exe -s -X utf8 .\ComfyUI\custom_nodes\TaoMate-RefVSR\tools\verify_single_gpu.py --comfy-root .
```

To try the [tea example](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip), copy all three files from `input/` into `ComfyUI/input/`. Start ComfyUI and drag `workflows/Tea.json` onto the canvas. Alternatively, append `--workflow /path/to/workflows/Tea_API.json --port 8188 --run` to the check command. This option accepts only the original tea graph and inputs. It submits one job to the local server, reports cache hits and checks all 121 frames of the saved MP4. For other clips, use the node directly.

### Restore a clip

1. After installing the node, restart ComfyUI and drag `custom_nodes/TaoMate-RefVSR/workflows/taomate_refvsr.json` onto the canvas. Choose a source video and your stills. For the API example, place `input.mp4`, `ref1.png`, and `ref2.png` in the input directory or change the filenames, then send the JSON as the `prompt` field to `POST /prompt`.
2. Connect zero to four individual images in order, starting at `reference_1`. They can have different sizes. Disconnect unused inputs and describe the role of each `<Picture N>` in the prompt. Optionally connect a matching opening frame to `hd_reference`. The same image may feed both sockets if appropriate.
3. Use `scale=3` and `size=2560x1440` for an 854×480 landscape input. Use `scale=2` for 1280×720. For portrait clips swap the width and height. Clear `size` for the scaled input dimensions. This field controls a center crop on the padded canvas.
4. Choose **balanced** and click **Run**. The example uses two Euler steps, sigma 0.5 and a fixed seed of 42. The node reports stage progress in ComfyUI. The console shows timing and peak CUDA memory. Save Video writes the result under `output/video/`. The runner outputs 24 fps and preserves source audio when present.

| Profile | CLI equivalent | How it uses memory |
| --- | --- | --- |
| **balanced** (node default) | `--low-vram` | Streams Qwen and DiT blocks from CPU to GPU. Computes each main block's AdaLN projections for all steps in one visit. Reorders QKV weights on the GPU. Splits token-wise projections, rotary embeddings and feed-forward layers into smaller batches. |
| **standard** | `--tp 1 --ulysses 1` | Keeps the active model's weights on the GPU. Requires a high-memory card. |

Both profiles use native BF16 projections, the same LoRA, the same paired upsampler and full-sequence attention at every step. The node launches a local inference process for each uncached run and returns the compressed video. Model loading is included in the run time. Use local SSD storage and allow room for memory-mapped weights, decoded frames and CPU video assembly. Longer clips and larger frames still increase attention cost, RAM, scratch space and VRAM. There is no fixed memory ceiling or automatic time-window fallback.

### Single-GPU measurements

Tested with ComfyUI 0.49.0 (frontend 1.61.21), Linux, Python 3.12 and PyTorch 2.11.0+cu130. Each silent 854×480 clip used 121 frames at 24 fps, two or three ordered 4K images, the first image as an HD prefix, 3× scaling, a 2560×1440 center crop, two steps, sigma 0.5 and seed 42. All runs used the [public pair](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/06dffdc041ee5db9aa867caa725a4ac5a6c92b70). Each job used one GPU. Device peaks include ComfyUI and CUDA overhead, sampled via `nvidia-smi` every 150 ms. Times include the worker startup, inference and Save Video.

The following comparison used the same Tea clip, prompt and two references on separate GPUs of the same model in one Linux host. The last row is the current default. Across all three runs, the decoded YUV frames matched exactly for all 121 frames.

| Balanced implementation | Peak host RSS | Peak device use | Elapsed |
| --- | ---: | ---: | ---: |
| Previous worker with torchrun | 78.77 GiB | 20.01 GiB | 607.67 s |
| Direct single-GPU worker | 77.94 GiB | 19.14 GiB | 600.59 s |
| **Direct worker with AdaLN precomputation and GPU QKV reordering** | **50.23 GiB** | **19.20 GiB** | **599.66 s** |

Host RSS sums ComfyUI and its child processes approximately every 0.22 seconds. It includes file-backed pages and can count shared pages more than once. The current run peaked during text and image encoding. The host had 480 GiB RAM. A 64 GB machine with a local SSD is a target for testing this example. Allow extra memory for other applications, larger clips and other nodes.

These runs used a PyTorch allocator limit of 22.05 GiB. The measurements do not establish minimum VRAM or system RAM requirements. Wall times vary with hardware, shared system load and filesystem caching. A single run per condition cannot establish a general speed difference.

For context, earlier runs before these two changes measured 93.46 GiB in standard mode and 20.02 GiB in balanced mode with the Tea clip on a different GPU. Four other clips (embroidery, felt, watch and ink bottles) used 19.62–20.15 GiB in the earlier balanced mode.

## Inference

**For best visual quality, we recommend targeting 2K output (2560 × 1440 or 1440 × 2560).** Choose `--scale` based on your input resolution:

### 1. 720p → 2K (2× scale)

```bash
python infer.py \
  --input input_720p.mp4 \
  --output outputs/restored_2k.mp4 \
  --model-root weights/MiniMax-H3 \
  --weights weights/TaoMate-RefVSR \
  --prompt-file prompt.txt \
  --ref reference.png \
  --scale 2
```

### 2. 480p → 2K directly (3× scale with multi-reference images)

```bash
python infer.py \
  --input input_480p.mp4 \
  --output outputs/restored_2k.mp4 \
  --model-root weights/MiniMax-H3 \
  --weights weights/TaoMate-RefVSR \
  --prompt-file prompt.txt \
  --ref ref_front.png \
  --ref ref_side.png \
  --scale 3 \
  --size 2560x1440
```

`--ref` is optional and repeatable. Supply references in the same order as the `<Picture 1>`, `<Picture 2>`, … references in your prompt. Use `--prompt-file prompt.txt` for a longer UTF-8 prompt. If a matching high-resolution opening frame is available, add `--hd-reference opening_frame.png`; it is a read-only prefix, not generated-frame feedback.

| Option | Default | Meaning |
| --- | --- | --- |
| `--scale` | `2` | Spatial scale: `2`, `3`, or `4` |
| `--size` | Input size × scale | Optional final center-crop size, e.g. `2560x1440` or `1440x2560` |
| `--steps` | `2` | Full-clip Euler steps; `1` is also supported |
| `--sigma` | `0.5` | Initial noise strength |
| `--seed` | `42` | Noise seed |
| `--tp`, `--ulysses` | `4`, `2` | Single-node parallel topology (`tp × ulysses` = GPU count) |
| `--low-vram` | off | CPU-backed single-GPU inference. Sets both parallel sizes to 1 and rejects conflicting values |
| `--work-dir` | System temporary directory | Location for decoded frames and intermediate media |

The video is sampled at **24 fps** over its full duration. The final output retains that duration to the nearest 24-fps frame and preserves the source audio content (AAC re-encoded). Inputs without audio remain silent. Output paths must be new files.

The input is edge-padded to the native spatial grid, encoded once, upsampled, denoised as one full sequence, decoded, and cropped back to the requested size. Codec spatial tiling and convolution tiling are memory optimizations; they do not create independently generated video windows.

## Usage Recommendations

For reference-guided restoration, we recommend **a detailed, content-specific prompt together with clear, high-quality reference images**.

- **Describe the actual video content.** Include the subject, clothing or objects, material textures, scene, lighting, motion, and details you want to recover. Keep the description consistent with the input video and references.
- **Choose clear, relevant references.** Use high-resolution images of the same person or object, with the relevant face, garment, or texture clearly visible. Avoid blurred, heavily compressed, or overexposed images.
- **Explain each reference's role.** Mention `<Picture 1>`, `<Picture 2>`, and so on in the prompt, and pass `--ref` images in that same order. State which appearance or texture each image should guide.
- **Use an HD opening frame only when it matches the video.** `--hd-reference` is for the corresponding high-resolution opening frame; use `--ref` for other appearance or detail references.

Example `prompt.txt` for a portrait clip with one matching reference image—adapt the subject, clothing, scene, and motion to your own inputs:

```text
A person with short dark hair is speaking and gently turning their head,
wearing a navy quilted jacket with a front zipper in a softly lit indoor scene.
Use <Picture 1> as the appearance reference for the person's face and hair,
and as the detail reference for the jacket's fabric, quilting, seams, and zipper.
Restore fine hair strands, natural skin texture, fabric grain, stitching,
and clean garment edges. Preserve the input video's facial expressions,
lip movements, head motion, body pose, framing, and camera movement.
Keep the original lighting, colors, and background consistent across frames.
Produce natural, temporally consistent detail without exaggerated sharpening.
```

## Roadmap

- [x] Interactive project page & 2K restoration gallery
- [x] Full-clip inference code & paired weights on Hugging Face
- [x] 4-way baseline comparisons (vs. NVlabs Open-H3 IC & MiniMax H3 Official)
- [x] Single-GPU inference with CPU offload and a ComfyUI workflow
- [ ] Multi-GPU memory benchmarks
- [ ] Technical report on arXiv

## Tests

```bash
python -m unittest discover -s tests -v
```

CPU tests check the node and workflow, worker cancellation, loader and offload behavior, full-clip forward counts, reference/audio immutability, prefix time alignment, and media duration/padding. They do not measure restoration quality or replace a CUDA end-to-end run.

End-to-end smoke tests passed on eight GPUs with the documented dependency versions. We tested a 1-second clip without references and a 6-second clip with reference-image and HD-prefix conditioning at 2× scale (256×256 output). The outputs retained all 24 and 144 frames respectively, preserved audio, passed full decoding and used exactly two full-clip forwards each. These tests check execution only.

## Paper / arXiv

<a name="paper-arxiv"></a>Coming soon.

## Citation

If you find TaoMate-RefVSR useful in your research or projects, please consider citing:

```bibtex
@misc{li2026taomaterefvsr,
  title  = {TaoMate-RefVSR: Reference-Based Two-Step Video Super-Resolution},
  author = {Xinyang Li and Zeran Xu and Bihan Li and Qiaonan Li and Qijun Gan and Chenwei Zhang and Meiguang Jin and Junfeng Ma},
  year   = {2026},
  howpublished = {\url{https://github.com/TaoLiveAIGC/TaoMate-RefVSR}}
}
```

## Related Projects

[TaoMate-H3](https://github.com/TaoLiveAIGC/TaoMate-H3) · [TaoMate](https://github.com/TaoLiveAIGC/TaoMate) · [TaoMate-FVSR](https://github.com/TaoLiveAIGC/TaoMate-FVSR) · [TaoMate-HD](https://github.com/TaoLiveAIGC/TaoMate-HD)

## Acknowledgements and License

We thank [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) for the Ref2VA foundation, [LBH-123-AI](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) for the MIT-licensed 3D latent upsampler on which our upsampler is based, and `hugging-apps` for hosting the single-GPU Gradio Space demo.

The H3 model and model derivatives are subject to the [MiniMax H3 Community License](third_party/MiniMax-H3-Community-License.txt), including its territorial and use terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software licenses and attribution.

**MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.**

## Usage Notice

For academic research and demonstration purposes only. No commercial use. All brands and materials belong to their respective rights holders. If you believe any content infringes your rights, please contact us for removal.
