# TaoMate-RefVSR — Project Page

**Authors**<br>
[Xinyang Li](mailto:lyon.lxy@taobao.com), [Zeran Xu](mailto:xuzeran.xzr@taobao.com), Bihan Li, Qiaonan Li, Qijun Gan, Chenwei Zhang, [Meiguang Jin](mailto:meiguang.jmg@taobao.com), Junfeng Ma

**Email** · [lyon.lxy@taobao.com](mailto:lyon.lxy@taobao.com) · [xuzeran.xzr@taobao.com](mailto:xuzeran.xzr@taobao.com) · [meiguang.jmg@taobao.com](mailto:meiguang.jmg@taobao.com)

This branch contains the static [project website](https://taoliveaigc.github.io/TaoMate-RefVSR/).

The [five-shot comparison](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550) shows NVIDIA Open-H3 IC, MiniMax H3 API and public RefVSR 1550-raw outputs. [See the input conditions, examples and limitations](examples/compare-1550/README.md).

The [interactive tea example](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/) uses the public 1550-raw release. [Inspect the experiment and workflows](examples/tea-1550/REPRODUCE.md) for a separate run with zero and two reference images, no HD opening frame and no transcribed label text.

- [Main repository](https://github.com/TaoLiveAIGC/TaoMate-RefVSR): full-clip inference code and documentation.
- [ComfyUI installation and workflow](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui) · [Workflow JSON](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/comfyui/workflows/taomate_refvsr.json) · Run locally on a single NVIDIA GPU using the existing `1550-raw` weights.
- [Model weights](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR): generator adapter and paired latent upsampler on Hugging Face.
- [Online Demo](https://huggingface.co/spaces/hugging-apps/taomate-refvsr): live single-GPU Gradio Space on Hugging Face.
- [Demo videos](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/releases/tag/demo-2026-12-04): original-quality MP4 files in this repository's Releases.
- Baseline comparison media (`media/baselines/`), figures, images, and fonts are stored in this branch. Font licenses are included in `fonts/`.

GitHub Pages serves the root of the `demo` branch. All displayed media are hosted on GitHub; source-attribution links are retained.

For academic research and demonstration purposes only. No commercial use. All brands and materials belong to their respective rights holders. If you believe any content infringes your rights, please contact us for removal.
