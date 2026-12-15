# Does the reference image matter when the prompt leaves out the label?

[Inspect the crops and motion](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/#test) · [Source video and photos](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip) · [Linux setup](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/comfyui#comfyui) · [Model files](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR)

Both runs use the **public 1550-raw release**. We asked the model to keep the lettering, without giving it any of the words or numbers printed on the box. We supplied no high-resolution first frame. The two runs differ in the reference images supplied to the model.

| Run | Static images | Drag onto ComfyUI | ComfyUI API |
| --- | --- | --- | --- |
| No references | None | [Tea-0refs.json](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/workflows/Tea-0refs.json) | [Tea-0refs-API.json](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/workflows/Tea-0refs-API.json) |
| Two references | Front, then side | [Tea-2refs.json](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/workflows/Tea-2refs.json) | [Tea-2refs-API.json](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/workflows/Tea-2refs-API.json) |

**Which file should I open?** First unzip the [tea package](https://raw.githubusercontent.com/TaoLiveAIGC/TaoMate-RefVSR/demo/examples/tea-1550/Tea-1550-ComfyUI.zip). Copy all three files inside `input/` directly to `ComfyUI/input/`. Save each canvas JSON in the table and drag it into ComfyUI. Run one at a time. Leave `hd_reference` disconnected in both. The API variants go in the `prompt` field of a local `POST /prompt` request. Save a copy of your results before changing settings.

The original `workflows/Tea.json` **inside the ZIP** reproduces the separate worked example at the top of the page. It supplies the lettering, both photos and an opening frame. The two files above remove those extra cues to test one variable. The controlled results on the page were generated with the CLI below. The canvas and API graphs mirror those settings. ComfyUI can re-encode media, so compare the pictures at the same time rather than relying on file hashes alone.

## Reproduce with the CLI

Use the [comfyui branch at the tested revision](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/f60fb5af306572bbd8d45a963ca492630c5cc134). The [Registry packaging commit](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/commit/473f0d997fa844d999a633397bc6ea0a0796e4b2) uses the same inference code. From that checkout, activate the inference worker environment, unzip the package into `tea/`, and adjust the two model paths if necessary. Run in Bash on a single NVIDIA GPU.

```bash
prompt='Restore this continuous product shot of a dark green rectangular tea box on a wooden tabletop. A hand slowly turns the box from front to side. Follow the original timing, camera framing, straight edges, floral illustration and warm light. Preserve the existing printing, small lettering and symbols as the surface rotates. Keep all packaging details stable over time.'
common=(
  --input tea/input/A_input.mp4
  --model-root weights/MiniMax-H3
  --weights weights/TaoMate-RefVSR
  --scale 3 --size 2560x1440 --steps 2 --sigma 0.5 --seed 42
  --low-vram --prompt "$prompt"
)
python infer.py "${common[@]}" --output noimg.mp4
python infer.py "${common[@]}" --output refs.mp4 \
  --ref tea/input/A_ref1.png --ref tea/input/A_ref2.png
```

For an existing [MiniMax H3 Ref2VA installation](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA), point `--model-root` to the folder containing `Ref2VA/`. The [paired 1550-raw files](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/06dffdc041ee5db9aa867caa725a4ac5a6c92b70) go together in the `--weights` directory.

## What to check

The silent AI-generated source is 854 × 480 at 24 fps. Expect 121 frames at 2560 × 1440 after a 3× upscale and center crop. Frame numbers start at zero. Compare all three points and play through the turn at normal speed.

| Frame | Time | Look for |
| --- | --- | --- |
| 24 | 1.00 s | Front lettering, weight and batch code |
| 60 | 2.50 s | The turning edge, thin strokes and English text |
| 108 | 4.50 s | The kettle, volume and water temperature |

![Matched frames in the source, the zero-reference run and the two-reference run](reference-test.jpg)

At frame 108 the no-reference output invents characters below the kettle. With two references, the same crop reads **200 mL** and **Water at 90°C**, matching the side photo. Parts of the English text still distort as the box turns at frame 60. The source itself contains some readable text. This comparison tests how well the outputs preserve the label.

[Watch all 121 frames at normal speed](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/reference-test.mp4) · [Front photo](frames/front.png) · [Side photo](frames/side.png)

Check against the original photos, especially when a character looks sharp. A plausible letter can still be wrong. This is one shot and one seed. Two separate GPUs of the same type ran the two conditions. Results can vary by hardware and software.

## Try a different shot

Use a short clip you can share. Replace the source in both workflows. In the two-image version, replace the front and side images with matching views of the same subject. Use the same prompt in both and leave out any wording you want to test. For a different input size, also adjust the scale and crop. If a detail changes, [report the frame and settings](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/issues/new) or [join the discussion](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/discussions/2). Feedback on failed runs is welcome. Share only material you have permission to publish and remove private data from any logs.

## 中文复现

下载示例 ZIP，把 `input/` 里的原片和两张参考图放进 `ComfyUI/input/`。从上表另存两份画布 JSON，分别拖入 ComfyUI 运行。两组都不连高清首帧，提示词都没写包装上的文字和数字，区别只有是否接入正、侧两张参考图。ZIP 自带的 `Tea.json` 是另一个演示，含首帧和标签文字。网页上的受控结果来自上面的单卡命令，画布和 API 工作流按相同参数配置。

从第 0 帧开始数。请看第 24 帧正面批号、第 60 帧转角英文、第 108 帧水量和温度。第 108 帧无图组出现错字，双图组可读出与参考图一致的 200 mL 和 90°C。第 60 帧双图组的部分英文仍有变形。原片本身已有可辨的字符。换自己的镜头时，两组都要改原片和提示词，再在双图组替换两张匹配的参考图。

For research and demonstration only. See the [project usage notice](https://github.com/TaoLiveAIGC/TaoMate-RefVSR#usage-notice) and [H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
