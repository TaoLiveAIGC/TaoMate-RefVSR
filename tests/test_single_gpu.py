"""CPU checks for standalone and distributed orchestration and media lifetimes."""

from contextlib import ExitStack
import gc
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from digitalhuman_h3.distributed import ParallelContext
from h3vsr import conditioning, media, pipeline


class RunnerTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory()))
        self.args = SimpleNamespace(tp=1, ulysses=1, work_dir=root / "工作 目录", input=root / "输入.mp4",
                                    output=root / "输出.mp4", scale=3, size=None, model_root=root,
                                    weights=root, prompt="细节", ref=[], hd_reference=None, seed=42,
                                    sigma=0.5, steps=2, low_vram=True)
        stack.enter_context(patch("builtins.print"))
        stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.cuda = stack.enter_context(patch.object(pipeline.torch, "cuda"))
        self.dist = stack.enter_context(patch.object(pipeline, "dist"))
        for name in ("prepare_media", "PreparedMedia", "encode_conditions", "load_weights", "partition_root",
                     "read_component_config", "upscale_latents", "MiniMaxH3NativePipeline", "denoise_latents",
                     "decode_output", "_stage_reporter", "free_cached_memory"):
            stack.enter_context(patch.object(pipeline, name))
        pipeline.PreparedMedia.load.return_value = SimpleNamespace(frame_count=22, geometry={
            "video_latent_t": 7, "video_latent_h": 4, "video_latent_w": 6,
        })
        pipeline.encode_conditions.side_effect = lambda *args, **kwargs: {"lr_native": "lr"}

    def test_standalone_has_no_collectives(self):
        pipeline.restore(self.args)
        self.assertEqual(self.dist.mock_calls, [])
        self.cuda.set_device.assert_called_once_with(0)
        for stage in (pipeline.encode_conditions, pipeline.decode_output):
            self.assertEqual(stage.call_args.kwargs["context"], ParallelContext())
        params = pipeline.MiniMaxH3NativePipeline.call_args.kwargs
        self.assertEqual((params["rank"], params["world_size"]), (0, 1))
        self.assertEqual(pipeline.denoise_latents.call_args.kwargs["steps"], 2)
        self.assertEqual(list(self.args.work_dir.iterdir()), [])

    def test_distributed_keeps_nccl_and_cleanup(self):
        self.args.tp, self.args.low_vram = 2, False
        os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="2", LOCAL_WORLD_SIZE="2")
        pipeline.restore(self.args)
        self.assertEqual(self.dist.init_process_group.call_args.args, ("nccl",))
        self.assertEqual(self.dist.new_group.call_count, 3)
        self.dist.broadcast_object_list.assert_called_once()
        self.dist.barrier.assert_called_once()
        self.dist.destroy_process_group.assert_called_once()
        pipeline.decode_output.side_effect = RuntimeError("decode failed")
        with self.assertRaisesRegex(RuntimeError, "decode failed"):
            pipeline.restore(self.args)
        self.assertEqual(self.dist.destroy_process_group.call_count, 2)
        self.assertEqual(list(self.args.work_dir.iterdir()), [])


class MappedVideoTests(unittest.TestCase):
    def test_windows_converter_can_keep_its_input_after_error(self):
        retained = []
        mappings = []

        def load(path):
            frames = np.load(path, mmap_mode="r")
            mappings.append(weakref.ref(frames))
            return frames

        def convert(chunk, device):
            retained.append(torch.from_numpy(chunk))
            if len(retained) > 1:
                raise RuntimeError("conversion failed")
            return retained[0].permute(3, 0, 1, 2)

        processor = SimpleNamespace(convert_numpy_to_tensor=convert, transform_tensor=lambda x: x)
        codec = SimpleNamespace(video_vae=SimpleNamespace(processor=processor), device="cpu")
        with TemporaryDirectory() as tmp, patch.object(sys, "platform", "win32"):
            path = Path(tmp) / "视频.npy"
            np.save(path, np.ones((17, 2, 2, 3), dtype=np.uint8))
            try:
                conditioning._encode_video(codec, load(path), seed=42)
            except RuntimeError as exc:
                self.assertIn("conversion failed", str(exc))
                gc.collect()
                self.assertIsNone(mappings[0]())
                path.unlink()
                self.assertEqual([int(t.sum()) for t in retained], [192, 12])
            else:
                self.fail("Expected converter error")

    def test_source_decode_error_releases_writable_map(self):
        mappings = []
        open_map = np.lib.format.open_memmap

        def record(*args, **kwargs):
            pixels = open_map(*args, **kwargs)
            mappings.append(weakref.ref(pixels))
            return pixels

        streams = [{"codec_type": "video", "width": 4, "height": 4, "duration": "0.04"}]
        frames = [{"best_effort_timestamp_time": "0"}]
        with TemporaryDirectory() as tmp, patch.object(media, "_probe", side_effect=[
            {"streams": streams}, {"frames": frames},
        ]), patch("av.open", side_effect=ValueError("bad input")), patch.object(np.lib.format, "open_memmap", record):
            source = Path(tmp) / "原 文件.mp4"
            source.touch()
            try:
                media.prepare_media(source, work_dir=Path(tmp))
            except ValueError as exc:
                self.assertIn("bad input", str(exc))
                gc.collect()
                self.assertIsNone(mappings[0]())
                (Path(tmp) / "source_rgb.npy").unlink()
            else:
                self.fail("Expected decoder error")


if __name__ == "__main__":
    unittest.main()
