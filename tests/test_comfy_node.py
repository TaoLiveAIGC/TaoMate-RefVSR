"""Exercise the ComfyUI bridge on CPU without a ComfyUI install or weights."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

import comfy_node as node


class Video:
    def __init__(self, source):
        self.source = source

    def get_stream_source(self):
        return self.source

    def get_active_trim_window(self):
        return (0, 0)


class NodeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        mm = SimpleNamespace(get_torch_device=lambda: torch.device("cpu"),
                             throw_exception_if_processing_interrupted=lambda: None)
        self.progress_bar = Mock()
        utils = SimpleNamespace(ProgressBar=self.progress_bar)
        modules = {
            "comfy": SimpleNamespace(model_management=mm, utils=utils),
            "comfy.utils": utils,
            "comfy.model_management": mm,
            "comfy_api.latest": SimpleNamespace(InputImpl=SimpleNamespace(VideoFromFile=Video)),
            "folder_paths": SimpleNamespace(models_dir=self.root, get_temp_directory=lambda: str(self.root)),
        }
        mock_modules = patch.dict(sys.modules, modules)
        mock_modules.start()
        self.addCleanup(mock_modules.stop)
        self.source = self.root / "原始 视频.mp4"
        self.source.touch()
        self.api = json.loads((node.ROOT / "workflows/taomate_refvsr_api.json").read_text(encoding="utf-8"))
        self.params = {k: v for k, v in self.api["4"]["inputs"].items() if not isinstance(v, list)}

    def test_ui_and_api_workflows_match(self):
        ui = json.loads((node.ROOT / "workflows/taomate_refvsr.json").read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in ui["nodes"]}
        for link, src, out, dst, slot, kind in ui["links"]:
            output = nodes[src]["outputs"][out]
            target = nodes[dst]["inputs"][slot]
            self.assertIn(link, output["links"])
            self.assertEqual(target["link"], link)
            self.assertEqual(output["type"], kind)
            self.assertEqual(target["type"], kind)
            self.assertEqual(self.api[str(dst)]["inputs"][target["name"]], [str(src), out])
        schema = node.TaoMateRefVSR.INPUT_TYPES()
        values = [self.params[k] for k in schema["required"] if k != "video"]
        values.insert(6, "fixed")
        self.assertEqual(nodes[4]["widgets_values"], values)
        self.assertEqual(self.params["profile"], "balanced")
        self.assertEqual(schema["required"]["profile"][1]["default"], self.params["profile"])

    def test_profiles_select_single_gpu_runner(self):
        for profile in ("balanced", "standard"):
            with self.subTest(profile=profile):
                self.params["profile"] = profile

                def run(command, directory, env, check_interrupt, steps):
                    self.assertEqual(command.count("--low-vram"), int(profile == "balanced"))
                    self.assertNotIn("torch.distributed.run", command)
                    self.assertEqual(command[1:5], ["-X", "utf8", "-u", str(node.ROOT / "infer.py")])
                    self.assertEqual(command[command.index("--steps")+1], "2")
                    self.assertNotIn("--ref", command)
                    Path(command[command.index("--output")+1]).write_bytes(b"result")

                with patch.object(node, "_run", run):
                    node.TaoMateRefVSR().restore(Video(str(self.source)), **self.params)

    def test_full_clip_ordered_refs_and_hd(self):
        def run(command, directory, env, check_interrupt, steps):
            self.assertEqual(steps, 2)
            self.assertEqual(command[0], "/python 环境/bin/python")
            self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
            for key in ("TEMP", "TMP", "TMPDIR"):
                self.assertEqual(env[key], str(directory))
            self.assertNotIn("torch.distributed.run", command)
            for key, value in {"--input": self.source, "--tp": 1, "--ulysses": 1,
                               "--size": "2560x1440", "--steps": 2, "--seed": 42}.items():
                self.assertEqual(command[command.index(key)+1], str(value))
            prompt = Path(command[command.index("--prompt-file")+1])
            self.assertEqual(prompt.read_text(encoding="utf-8"), "图像\n<Picture 1>")
            files = [command[i+1] for i, arg in enumerate(command) if arg in ("--ref", "--hd-reference")]
            self.assertEqual([Path(f).stem for f in files], ["reference_1", "reference_2", "hd_reference"])
            for file, size in zip(files, [(5, 3), (2, 4), (8, 8)]):
                with Image.open(file) as im:
                    self.assertEqual(im.size, size)
                    self.assertEqual(im.getpixel((0, 0)), (128, 128, 128))
            Path(command[command.index("--output")+1]).write_bytes(b"compressed result")

        self.params["prompt"] = "图像\n<Picture 1>"
        refs = [torch.full((1, h, w, 3), 0.5) for w, h in [(5, 3), (2, 4), (8, 8)]]
        with patch.object(node, "_run", run), patch.dict(os.environ, TAOMATE_PYTHON="/python 环境/bin/python"):
            result, = node.TaoMateRefVSR().restore(Video(str(self.source)), **self.params,
                                                  reference_1=refs[0], reference_2=refs[1], hd_reference=refs[2])
        self.assertEqual(result.source.read(), b"compressed result")
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_rejects_gaps_and_batches(self):
        for kwargs in [dict(reference_2=torch.zeros(1, 2, 3, 3)), dict(reference_1=torch.zeros(2, 2, 3, 3))]:
            with self.assertRaises(ValueError):
                node.TaoMateRefVSR().restore(Video(str(self.source)), **self.params, **kwargs)
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_trimmed_video_uses_edited_source(self):
        video = Video(str(self.source))
        video.get_active_trim_window = lambda: (1, 5)
        video.save_to = Mock()
        output = node._video_file(video, self.root)
        self.assertNotEqual(output, self.source)
        video.save_to.assert_called_once_with(str(output))

    def test_cuda_visibility(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,7"):
            self.assertEqual(node._worker_env(torch.device("cuda:1"), "standard")["CUDA_VISIBLE_DEVICES"], "7")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,7")

    def test_cpu_host_does_not_pass_parent_ranks(self):
        inherited = dict(LOCAL_RANK="2", RANK="2", WORLD_SIZE="4", LOCAL_WORLD_SIZE="4",
                         MASTER_ADDR="localhost", MASTER_PORT="29500", TORCHELASTIC_RUN_ID="parent")
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,7", **inherited):
            env = node._worker_env(torch.device("cpu"), "standard")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")
            self.assertTrue(set(inherited).isdisjoint(env))
            self.assertEqual(os.environ["LOCAL_RANK"], "2")

    def test_isolated_python_imports_checkout(self):
        # Like the portable ._pth setup, -I excludes the script folder and PYTHONPATH.
        run = subprocess.run([sys.executable, "-I", "-X", "utf8", "-u", str(node.ROOT / "infer.py"), "--help"],
                             cwd=self.root, capture_output=True, encoding="utf-8", check=True)
        self.assertIn("--low-vram", run.stdout)

    def test_balanced_allocator_default_respects_existing_config(self):
        cpu = torch.device("cpu")
        with patch.dict(os.environ, clear=True):
            self.assertEqual(node._worker_env(cpu, "balanced")["PYTORCH_ALLOC_CONF"], "expandable_segments:True")
            self.assertNotIn("PYTORCH_ALLOC_CONF", node._worker_env(cpu, "standard"))
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
            self.assertNotIn("PYTORCH_ALLOC_CONF", node._worker_env(cpu, "balanced"))
            del os.environ["PYTORCH_CUDA_ALLOC_CONF"]
            os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:False"
            self.assertEqual(node._worker_env(cpu, "balanced")["PYTORCH_ALLOC_CONF"], "expandable_segments:False")

    def test_worker_progress_tracks_only_ordered_milestones(self):
        for steps in (1, 2):
            with self.subTest(steps=steps):
                self.progress_bar.reset_mock()
                lines = ["Preparing source video and audio", "Encoding video, text and ordered references",
                         "Input frames: 121", "Loading the text encoder and encoding the prompt",
                         "Upscaling the full video latent", "Loading the H3 backbone and RAW adapter",
                         "[rank 0] DiT and adapter loading: 13.00s",
                         *(f"Full clip: Euler step {i}/{steps}" for i in range(1, steps + 1)),
                         "Decoding the full sequence", "Preparing source video and audio", "Saved output.mp4"]
                log = "\n".join(lines)
                with patch("builtins.print"):
                    node._run([sys.executable, "-c", f"print({log!r})"],
                              self.root, os.environ.copy(), lambda: None, steps)
                self.progress_bar.assert_called_once_with(8 + steps)
                updates = self.progress_bar.return_value.update_absolute.call_args_list
                self.assertEqual([call.args[0] for call in updates], list(range(1, 9 + steps)))

    def test_worker_failure_and_cancellation_propagate(self):
        with self.assertRaisesRegex(RuntimeError, "exited with code 7"):
            node._run([sys.executable, "-c", "raise SystemExit(7)"], self.root, os.environ.copy(), lambda: None, 2)
        with self.assertRaises(KeyboardInterrupt):
            node._run([sys.executable, "-c", "import time; time.sleep(10)"],
                      self.root, os.environ.copy(), Mock(side_effect=KeyboardInterrupt), 2)

    def test_windows_cancellation_targets_only_worker_tree(self):
        process = Mock(pid=318)
        process.poll.return_value = 1
        with patch.object(sys, "platform", "win32"), patch.object(subprocess, "CREATE_NO_WINDOW", 123, create=True), \
                patch.object(subprocess, "run") as taskkill:
            node._stop_worker(process)
            args = taskkill.call_args.args[0]
            self.assertTrue(args[0].endswith("taskkill.exe"))
            self.assertEqual(args[1:], ["/PID", "318", "/T", "/F"])
            process.kill.assert_not_called()
            process.wait.assert_called_once()
            process.poll.return_value = None
            taskkill.side_effect = OSError("missing taskkill")
            node._stop_worker(process)
            process.kill.assert_called_once()
            self.assertEqual(process.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
