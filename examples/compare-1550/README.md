# Which 2K upscale preserves the watch engraving?

[Watch the five clips](https://taoliveaigc.github.io/TaoMate-RefVSR/#compare-1550) · [Open the full-size comparison](comparison-1550.jpg) · [Try the 1550-raw weights](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR) · [ComfyUI setup](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui)

At 4.50 s in the watch clip, look below the exposed gear. **RefVSR 1550-raw and the official MiniMax H3 2K API both preserve `T-08 / 036`. The **NVIDIA Open-H3 IC** result reads like `035`, as does the blurry draft. The reference photo shows `036`.** Now check the rest of the dial, where the API resolves crisp edges inside the mechanism.

![Four columns show the 480p input and three 2K workflows on the same five AI-generated shots](comparison-1550.jpg)

[Open the 25-second comparison video](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/compare-1550/comparison-1550.mp4) · [Inspect the tea box at frames 24, 60 and 108](tea-vs.jpg)

## Check the details yourself

These two crops come directly from the high-resolution **reference inputs**. Compare the engraving with the watch row and the volume with the red bottle row.

| Watch reference | Red bottle reference |
| --- | --- |
| ![Original dial engraving T-08 / 036](watch-reference.jpg) | ![Original red bottle label reads 30 mL](ink-reference.jpg) |

Frame numbers start at zero in each shot. The local times below apply within that shot. The video plays the 121 frames of each clip in sequence at 24 fps.

| Shot | Where to look | What we saw |
| --- | --- | --- |
| Tea box | 1.00 s, frame 24 | The reference says `LOT G07 / 02`. RefVSR and MiniMax retain the G. In the Open-H3 IC output it resembles a zero. Small English letters still deform on the turn in the RefVSR clip. |
| Embroidered egret | 1.00 s, frame 24 and 2.50 s, frame 60 | The layers of wing feathers are easier to separate in both reference-guided outputs. The pale stitching on the moving cuff stands out particularly well in RefVSR. |
| Felt bird and rabbit | 2.50 s, frame 60 | Look at the red seam on the crescent bag. RefVSR and MiniMax resolve individual stitches. The API also resolves finer fibers along the bird's head. |
| Watch | 4.50 s, frame 108 | Compare the final digit in `T-08 / 036` and the lettering in `21 JEWELS`. Read the marks before judging sharpness. |
| Ink bottles | 2.00 s, frame 48 and 4.00 s, frame 96 | The red bottle says `30 mL`. It looks like `10 mL` in the Open-H3 IC crop. Both reference-guided runs show 30 mL. During the overlap, the small type is still unstable. |

These observations come from five selected AI-generated clips. They illustrate a workflow with access to the original stills. They do not establish a general ranking or an accuracy rate.

## How the runs differ

All three pipelines started with the same 854 × 480, 24 fps source for each case. All three outputs are 2560 × 1440. The side-by-side video uses frames 0–120 and crops the corresponding area in each output to account for the different input geometry.

[Source and output SHA-256 checksums](source-sha256.json) identify the 20 original video files before presentation crops. A through E correspond to the five rows above.

| Pipeline | Conditioning | Preparation and sampling |
| --- | --- | --- |
| [NVIDIA NVlabs Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) | Video and original generation prompt, no additional stills | Resize to 1366 × 768, center crop to 1344 × 768, pad to 124 frames, `up3`, three steps, seed 0. |
| [MiniMax H3 official 2K regeneration API](https://platform.minimax.cn/docs/api-reference/video-generation-v2-regeneration) | Original generation prompt and the same reference photos used for RefVSR | Resize to 1344 × 756, pad six rows at top and bottom and three frames at the end. The hosted API controls sampling. Use the first 121 of 124 returned frames. |
| [TaoMate-RefVSR public 1550-raw](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/06dffdc041ee5db9aa867caa725a4ac5a6c92b70) | Original 480p clip, ordered stills, the first still as an HD opening frame, and a restoration prompt including relevant label text | Single-GPU ComfyUI `balanced`, 3× scale, 2560 × 1440 center crop, two Euler steps, sigma 0.5, seed 42. |

**Which NVIDIA release?** We used NVIDIA NVlabs Open-H3-Regenerate-2K-IC with the three-step up3 sampler in all five shots.

**Which MiniMax release?** We used the hosted 2K regeneration endpoint. MiniMax also publishes [H3 base weights](https://huggingface.co/MiniMaxAI/MiniMax-H3), which RefVSR uses. The hosted system and the downloadable base model are distinct.

**What did the photos contribute?** The three pipelines use different prompts, stills, sampling, preprocessing and encoders. To isolate the effect of stills in RefVSR, we also ran a [separate zero-versus-two-photo test](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/#test) with the same seed and prompt, no label text and no HD opening frame. [Repeat both conditions](../tea-1550/REPRODUCE.md).

The [earlier four-way player](https://taoliveaigc.github.io/TaoMate-RefVSR/#comparisons) shows experimental step2900_raw outputs. This page and the five-shot video above use the released 1550-raw checkpoint. For academic research and demonstration. See the [project usage notice](https://github.com/TaoLiveAIGC/TaoMate-RefVSR#usage-notice).
