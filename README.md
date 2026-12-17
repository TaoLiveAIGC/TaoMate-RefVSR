<div align="center">

# TaoMate-RefVSR

### Reference-Based Two-Step Video Super-Resolution

**Authors**<br>
[Xinyang Li](mailto:lyon.lxy@taobao.com), [Zeran Xu](mailto:xuzeran.xzr@taobao.com), Bihan Li, Qiaonan Li, Qijun Gan, Chenwei Zhang, [Meiguang Jin](mailto:meiguang.jmg@taobao.com), Junfeng Ma

**Email** · [lyon.lxy@taobao.com](mailto:lyon.lxy@taobao.com) · [xuzeran.xzr@taobao.com](mailto:xuzeran.xzr@taobao.com) · [meiguang.jmg@taobao.com](mailto:meiguang.jmg@taobao.com)

**Got the motion right but the label is blurry?** Keep your favorite 480p take and use reference photos to guide a two-step upscale to 2K.<br>
Built on **H3-Ref2VA** by the [TaoLiveAIGC Team](https://github.com/TaoLiveAIGC) (Taobao & Tmall Group).

[![Project Page & Demos](https://img.shields.io/badge/Project%20Page-Interactive%20Demos-blue)](https://taoliveaigc.github.io/TaoMate-RefVSR/)
[![Model Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR)
[![Try online with the ZeroGPU guide](https://img.shields.io/badge/Try%20Online-ZeroGPU%20Guide-2ea043)](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/zerogpu/)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Single_GPU-187968)](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui)
[![Baseline Comparisons](https://img.shields.io/badge/Comparisons-NVIDIA%20IC%20vs%20MiniMax%20vs%201550-153c30)](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550)
[![arXiv: Coming soon](https://img.shields.io/badge/arXiv-Coming%20soon-red)](#paper-arxiv)

**Which upscale keeps the watch engraving intact?** At 4.5 seconds, both **RefVSR 1550-raw** and the **MiniMax H3 2K API** preserve `T-08 / 036`. The **NVIDIA Open-H3 IC** result reads like `035`, as does the blurry draft. The reference photo shows `036`. The same three workflows also differ on the tea label, embroidery, felt and ink bottles.

[![The same five 480p clips compared with NVIDIA Open-H3 IC, the MiniMax H3 2K API and the public RefVSR 1550-raw release.](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/compare-1550/comparison-1550.jpg)](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550)

[**Watch all five comparisons**](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550) · [Full-size image](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/compare-1550/comparison-1550.jpg) · [How we ran each method](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/demo/examples/compare-1550)

On these shots, RefVSR makes the small print and embroidery easier to distinguish than Open-H3 IC. It often comes close to the official API. The cuff stitching stands out more in our result, while the API resolves finer felt fibers. We supplied reference photos to RefVSR and MiniMax. The NVIDIA run used the video and prompt alone. Prompts, preprocessing and encoding differ.

[**Inspect the tea label frame by frame**](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/) · [**Try your own clip online**](https://huggingface.co/spaces/hugging-apps/taomate-refvsr) · [**Get the ComfyUI example**](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip)

The tea example includes two reference photos, an HD opening frame and a prompt with the printed text. [Test zero versus two photos without the label text or opening frame.](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/#test)

</div>

## News

- **December 17, 2026** · [**We tested the community INT8 workflow on all five clips**](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/). Thanks to [1Kynx](https://github.com/1Kynx/ComfyUI-TaoMate-RefVSR) for the native ComfyUI integration and [Denoche](https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR) for the PCA r16 LoRA.

- **December 15, 2026** · [**Does the reference photo matter?**](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/#test) Compare zero and two photos on the same 480p clip using public 1550-raw weights. [Run the controlled test](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/blob/demo/examples/tea-1550/REPRODUCE.md) with the CLI or download the matching workflows.

- **December 15, 2026:** The [**ComfyUI node and workflow**](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui) are available on the dedicated `comfyui` branch. Run on one NVIDIA GPU using the existing `1550-raw` weights.

- **December 15, 2026:** Added **4-way interactive baseline comparisons** against [NVlabs Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) and [MiniMax H3 Official 2K](https://platform.minimax.cn/docs/api-reference/video-generation-v2-regeneration) on the [project page](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons), and linked the live single-GPU [Hugging Face Space demo](https://huggingface.co/spaces/hugging-apps/taomate-refvsr) (hosted by `hugging-apps`).
- **December 10, 2026:** Released full-clip inference code and the **TaoMate-RefVSR adapter + paired latent upsampler** on [Hugging Face](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR).
- **December 4, 2026:** Updated the effect demos and released the [interactive project page](https://taoliveaigc.github.io/TaoMate-RefVSR/).

## Community INT8 workflow

[Get the native ComfyUI nodes and 2× example](https://github.com/1Kynx/ComfyUI-TaoMate-RefVSR) · [Get the experimental PCA r16 LoRA](https://huggingface.co/Denoche/ComfyUI-TaoMate-RefVSR) · [Comfy-Org’s Ref2VA INT8 ConvRot](https://huggingface.co/Comfy-Org/MiniMax-H3)

We set the community example to **3×** and ran both workflows on five 480p clips, matching the reference images, HD opening frames and prompts. At 2560 × 1440, the community workflow averaged **214 seconds per clip** versus **610 seconds** for our balanced 1550-raw workflow. The **2.85× speedup** covers the full run, including loading and export. The workflows also use different attention methods, model components and runtimes.

| 1550-raw · balanced | Community · INT8 + PCA r16 |
|:---:|:---:|
| [![Tea label at frame 24 with the original 1550-raw workflow](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/media/A024-base.png)](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/?frame=A024) | [![The same label at frame 24 with the community INT8 workflow](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/media/A024-int8.png)](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/?frame=A024) |

Both results preserve the tea batch code `G07 / 02` in this frame. On the moving ink bottle, **INK** briefly blurs more in the INT8 result. [**Compare all five clips**](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/) · [See the moving label](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/?frame=E033) · [中文对比](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/int8/?lang=zh)

## Try Online (Zero Setup)

1. Open the [**tea box guide**](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/zerogpu/), unzip the sample pack and copy the prompt.
2. Sign in to Hugging Face and open the [**ZeroGPU Space**](https://huggingface.co/spaces/hugging-apps/taomate-refvsr). Upload the video and both photos in the order shown. Use the front photo again for **HD opening frame**.
3. In **Advanced settings**, start with **1 second** (default 2, maximum 3). Leave **Euler steps** at **2** and click **Restore 2×**.

If you hit your daily ZeroGPU limit, [view the tea box (1 s) and watch (2 s) results](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/zerogpu/). The Space upscaled both clips from 854 × 480 to 1708 × 960 at 24 fps.

## Run locally in ComfyUI

**Start with [the tea box example](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip).** After installing the node, copy the three files from `input/` to `ComfyUI/input/`, drop `workflows/Tea.json` onto the canvas and click **Run**. Watch the side panel rotate into view at 4.5 s. The front image also guides the opening frame. Small lettering can change in motion.

The ZIP contains no weights. Reuse a matching original H3 Ref2VA directory and add the [RefVSR weights and config](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/main) (3.86 GB). A fresh base download adds about 144 GB. The browser demo previews up to 3 seconds at 2×, while the local tea example uses 3×.

[Install from the `comfyui` branch](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui) · [Registry review for v0.1.0](https://github.com/Comfy-Org/registry-backend/issues/395) · [Download the workflow JSON](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/comfyui/workflows/taomate_refvsr.json) · [View the API example](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/blob/comfyui/workflows/taomate_refvsr_api.json)

Install the `comfyui` branch under `custom_nodes`, follow the setup guide, then restart ComfyUI and drag the workflow onto the canvas. Connect a video and up to four reference images. The default **balanced** profile uses the existing MiniMax-H3 Ref2VA base, TaoMate adapter and paired upsampler.

In a [Linux test](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#single-gpu-measurements), a single GPU processed 121 frames from 854 × 480 to 2560 × 1440 in about 10 minutes. Peak device usage was 19.20 GiB and peak host RSS was 50.23 GiB. Longer clips need more memory. Windows support is experimental.

### Check your first run

For the 18 MB tea example, expect a silent 2560 × 1440 clip with 121 frames at 24 fps. Compare your result with [our full-speed crops](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/). At 1 second, inspect the batch code. At 2.5 seconds, check the English lettering on the turning edge. At 4.5 seconds, compare the temperature to the side photo. A sharp character can still be wrong.

Next, swap in your own short clip and matching views. Update the prompt and crop size. Disconnect `hd_reference` if the photo does not match the first frame. If a letter flickers or setup fails, [tell us which frame or step went wrong](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/issues/new?template=refvsr-reproduction.md). A short description is enough.

## Overview

[![TaoMate-RefVSR overview](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/teaser/teaser-research-desktop.jpg)](https://taoliveaigc.github.io/TaoMate-RefVSR/)

TaoMate-RefVSR uses optional reference images to guide **two-step video super-resolution directly to 2K**. Instead of paying for repeated high-resolution video generations during prompt/motion iteration, creators can draft at low resolution (e.g., 480p), select the best clip, and recover fine product lettering, serial numbers, logos, and material textures from their original high-resolution reference photos in **2 Euler steps**.

A learned 3D latent upsampler restores spatial resolution directly in latent space, followed by a RAW generator LoRA adapter on the **H3-Ref2VA** backbone. Our latent upsampler is based on **[LBH-123-AI's 3D latent upsampler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)**, adapted for TaoMate-RefVSR and released with its paired generator adapter. See [third-party notices](THIRD_PARTY_NOTICES.md) for the architectural adaptations and MIT attribution.

The public runner processes the **entire input clip in each denoising step**. It does not split generation into three-second windows, carry generated frames between windows, or truncate the input to a fixed duration. Native VAE alignment padding is removed from the final video. Longer clips require more GPU memory; there is no automatic windowed fallback.

## Baseline Comparisons

[**Public 1550-raw comparison**](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550) · [Five-scene video](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/compare-1550/comparison-1550.mp4) · [Methods and limitations](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/demo/examples/compare-1550)

### Earlier experimental comparison · step2900_raw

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
git clone https://github.com/TaoLiveAIGC/TaoMate-RefVSR.git
cd TaoMate-RefVSR
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

The default launch uses one node with **8 GPUs** (`--tp 4 --ulysses 2`). `--tp` controls tensor parallelism and `--ulysses` controls sequence parallelism; set their product to match your available GPU count (e.g., `--tp 2 --ulysses 2` for 4 GPUs or `--tp 1 --ulysses 1` for a single high-memory GPU). Memory usage depends on the complete clip's duration, resolution, and reference images.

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
  --include adapter.safetensors upsampler.safetensors config.json \
  --local-dir weights/TaoMate-RefVSR
```

The adapter and upsampler are released as a matched pair and retain their original FP32 tensors. Hugging Face provides the adapter as one complete file. The generator uses **RAW, not EMA**, weights with LoRA rank/alpha 128. The base model is not bundled. No training code, optimizer state, or datasets are included.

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
- [x] [Single-GPU inference with CPU offload and a ComfyUI workflow](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui)
- [ ] Multi-GPU memory benchmarks
- [ ] Technical report on arXiv

## Tests

```bash
python -m unittest discover -s tests -v
```

CPU tests check full-clip forward counts, reference/audio immutability, prefix time alignment, and media duration/padding. They do not measure restoration quality or replace a CUDA end-to-end run.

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
