# Blank tea carton experiment

[Open the synchronized comparison](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/blank-tea/) · [Start at 480p](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/blank-tea/?size=480)

A reader asked if a video upscaler can use a photo to put a word on a surface where the draft has no letter strokes at all. We used a box with a blank front, made two different labels and tested each one separately.

## What changed

- We took a still from our original tea example, removed the lettering with an image editing model and typeset two labels on that same clean image. We used a new H3 video of the box, so the motion differs from our previous tea clip.
- For generation we supplied **only** [the blank image](blank.png) and a [prompt for a clean, unmarked box](generation-prompt.txt). We requested native H3 Ref2VA, a 768 px short edge, a 16:9 target, 5 seconds, 20 steps and seed 42. Prompt enhancement and color optimization were off. The [silent input](input.mp4) preserves the generated video stream. Use it for an exact starting point.
- We made a [480p copy](480/input.mp4) from that same video. It has the same motion and frame order. This is a downsample, so it does not test the quirks of generating natively at 480p.
- Each resolution has three runs. One used the video alone, one also used [A](ref-A.png), and one also used [B](ref-B.png). All used the same [restoration prompt](restoration-prompt.txt). It tells the model where to place print and asks it to match the photo. Neither prompt contains a target string. The code adds an image placeholder when a reference is present. No HD opening frame, masks, tracking, retouching or label overlays were used to produce the restored videos.
- Both references are 1672 × 941. Comparing RGB pixels, 35,584 differ between them. Zero pixels differ outside the three text regions, including when compared with the blank image. See [the label coordinates and image hashes](reference-check.json). The bounds are left, top, right, bottom in pixels with the right and bottom edges excluded.

| Still | Tea name | Word | Batch |
| --- | --- | --- | --- |
| A | 桂花乌龙 | AMBER | K7M-41 |
| B | 茉莉绿茶 | CLOUD | P3X-86 |

## Did the label follow the photograph?

**No readable label appeared in this shot.** At both input resolutions, swapping A for B left all three print areas without readable words or codes. The no-photo controls also stayed blank. The recognizer returned no text inside the three regions in 744 output frames across the six runs. We also inspected frames during the turn and at both ends. An independent AI review of six anonymized frames from each run found no legible text on the carton.

These are consecutive frames from one shot with one seed. They do not measure success across 744 independent attempts. The [earlier tea example](https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/#test) already had visible strokes. That shot, reference count and scale differ, so the two experiments cannot tell us how much of an initial stroke is necessary.

### Two extra checks at 480p

We kept the seed, 2× scale, two steps and prompt fixed. We did not mix these five runs into the six-run result above.

| Change from the main 480p runs | No photo | Photo A | Photo B |
| --- | --- | --- | --- |
| Increase sigma from 0.5 to 0.8 | [Video](480/sigma-08/no-ref.mp4) | [Video](480/sigma-08/A.mp4) | [Video](480/sigma-08/B.mp4) |
| Also use the same photo for HD conditioning at sigma 0.5 | N/A | [Video](480/hd/A.mp4) | [Video](480/hd/B.mp4) |

At higher sigma the four-petal emblem became a star and the distant hills turned blue in the no-photo run. Both photo runs stayed closer to the input artwork. Neither printed label appeared. The no-photo output has some faint marks near the bottom. The recognizer returned an unrelated low-confidence string in frame 33 only, which did not match either batch code. [Compare the four crops at sigma 0.8](480/sigma-08/comparison.mp4).

For the HD check we supplied the same printed photograph twice, once as a static reference and once as an HD conditioning image. The encoder repeats it internally to form a five-frame prefix. We did not insert a printed frame into the input video. Neither HD run gave us a legible label. See [the additional OCR readings](OCR-extra.csv).

To repeat these checks, use just the 480p input in the command below and choose new output paths. For the first check replace `--sigma 0.5` with `--sigma 0.8` for all three variants. For the second check keep `--sigma 0.5` and add `--hd-reference "$case_dir/ref-$variant.png"` to the A and B runs.

## What to look for

The generator returned 124 frames at 24 fps (5.167 seconds). Both inputs and all six outputs share that timeline. Frames are numbered from 1. The box starts front-facing, a hand turns it to the side and it comes back to face the camera. Compare frames 1, 32, 52, 67, 91 and 124. Inspect the word below the landscape and the smaller code below the gold rule.

| Input | Restored size | Input clip | No reference | With A | With B | Synchronized crops |
| --- | --- | --- | --- | --- | --- | --- |
| 1344 × 768 | 2688 × 1536 | [H3](input.mp4) | [Control](no-ref.mp4) | [A](A.mp4) | [B](B.mp4) | [Compare](comparison.mp4) |
| 840 × 480 | 1680 × 960 | [Downsample](480/input.mp4) | [Control](480/no-ref.mp4) | [A](480/A.mp4) | [B](480/B.mp4) | [Compare](480/comparison.mp4) |

The four-column videos show the same fixed region in each stream. In the 1344 × 768 source the crop starts at (608, 24) and covers 384 × 720 pixels. The 840 × 480 crop starts at (380, 15) and covers 240 × 450. We double those coordinates for each 2× result. Every column displays 464 × 870 pixels. The captions are outside the crops. Use the full-frame files for judgments about fine print.

## How we checked for words

We visually checked the source frames. We also ran Apple Vision text recognition on every frame, using the accurate setting with Simplified Chinese and English and language correction disabled. We scanned the region from 30% to 90% of the frame width. For each line we used the center of its detected box, measured from the top left. The carton region spans 43% to 75% of frame width. The tea name covers 17% to 33.5% of frame height, the English word 60% to 77.9%, and the batch code 78.5% to 92%. We joined detections left to right after Unicode NFKC normalization and removal of spaces. Case and punctuation matter.

The same recognizer read all six fields on the reference stills encoded as single-frame clips. Neither source yielded a reading in the label regions in any of its 124 frames. A reader can see a partial letter that OCR misses, so a missed match alone does not establish that a region is blank. The [frame log](OCR.csv) lists the readings. In that log, output names with a 480- prefix use the downsampled input.

## Run the six comparisons

Use the installation instructions for [this code revision](https://github.com/TaoLiveAIGC/TaoMate-RefVSR/tree/473f0d997fa844d999a633397bc6ea0a0796e4b2). We used the public [1550-raw checkpoint](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR/tree/06dffdc041ee5db9aa867caa725a4ac5a6c92b70) and [H3 Ref2VA files](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc/Ref2VA). The H3 installation directory should contain Ref2VA/. From the code repository root, run the following in Bash. Use a fresh output directory. The script downloads the inputs only.

```bash
set -eu
base=https://taoliveaigc.github.io/TaoMate-RefVSR/examples/blank-tea
case_dir=blank-tea
mkdir -p "$case_dir"/{480,out-768,out-480}
for f in input.mp4 480/input.mp4 restoration-prompt.txt ref-A.png ref-B.png; do
  curl -fLsS "$base/$f" -o "$case_dir/$f"
done
for h in 768 480; do
  input="$case_dir/input.mp4"
  if [ "$h" = 480 ]; then input="$case_dir/480/input.mp4"; fi
  for variant in no-ref A B; do
    refs=()
    if [ "$variant" != no-ref ]; then refs=(--ref "$case_dir/ref-$variant.png"); fi
    python infer.py --input "$input" --output "$case_dir/out-$h/$variant.mp4" \
      --model-root weights/MiniMax-H3 --weights weights/TaoMate-RefVSR \
      --prompt-file "$case_dir/restoration-prompt.txt" \
      --scale 2 --sigma 0.5 --seed 42 --steps 2 --low-vram --tp 1 --ulysses 1 "${refs[@]}"
  done
done
```

To regenerate the 480p input with FFmpeg instead of downloading it, use the following command in the experiment directory.

```bash
ffmpeg -i input.mp4 -vf 'scale=-2:480:flags=lanczos,setsar=1' -map 0:v:0 \
  -c:v libx264 -threads 4 -crf 10 -preset slow -pix_fmt yuv420p -an \
  -map_metadata -1 -movflags +faststart input-480.mp4
```

Exact output bytes can vary by hardware, software and encoders. The [SHA-256 list](checksums.json) identifies the files distributed here.

## Model file checksums

```text
c23399f5b9d848308f9620cbb2f62b711f797b379d649d5b00df3c4061b71f86  adapter.safetensors
f7f439ad819d257f2c1615fd7bf2b82872f15ad27d1dfc7d831c711c33660d64  upsampler.safetensors
2ddafc25615f45d1887f140187e1853c406c61d8fafb5fa291f42bb19c84fcb7  config.json
```
