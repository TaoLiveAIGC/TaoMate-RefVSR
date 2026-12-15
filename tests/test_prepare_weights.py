"""Exercise the offline planner and simulate confirmed downloads without a GPU."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import prepare_weights as prep


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "测试 目录"
        self.root.mkdir()
        (self.root / "main.py").touch()
        self.download = Mock(side_effect=self.mock_hub)
        fake = SimpleNamespace(hf_hub_download=self.download)
        mocks = [patch.dict(sys.modules, {"huggingface_hub": fake}),
                 patch.dict(os.environ, {"TAOMATE_MODEL_ROOT": str(self.root / "base"),
                                         "TAOMATE_WEIGHTS": str(self.root / "pair")})]
        for p in mocks:
            p.start()
            self.addCleanup(p.stop)
        self.output = StringIO()

    @staticmethod
    def mock_hub(*, repo_id, filename, revision, local_dir, endpoint, token):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"ok")
        return path

    def call(self, *args, reply=""):
        with redirect_stdout(self.output), patch("builtins.input", return_value=reply):
            return prep.main(["--comfy-root", str(self.root), *args])

    def test_offline_plan_never_creates_files(self):
        self.assertEqual(self.call(), 1)
        for text in ("Missing (81)", "Missing (3)", "144.05 GB", "3.86 GB"):
            self.assertIn(text, self.output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.root / "main.py"])
        self.download.assert_not_called()

    def test_default_and_portable_paths(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(prep.directories(self.root), {
                "refvsr": self.root / "models/TaoMate-RefVSR",
                "h3": self.root / "models/MiniMax-H3/Ref2VA",
            })
            portable = self.root / "ComfyUI"
            portable.mkdir()
            (portable / "main.py").touch()
            self.assertEqual(prep.directories(self.root)["h3"], portable / "models/MiniMax-H3/Ref2VA")
        with patch.dict(os.environ, TAOMATE_MODEL_ROOT=str(self.root / "Ref2VA")):
            self.assertEqual(prep.directories(self.root)["h3"], self.root / "Ref2VA")

    def test_quits_before_download_if_disk_is_full(self):
        with patch.object(prep.shutil, "disk_usage", return_value=SimpleNamespace(free=1000)):
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                self.call("--download", "h3", reply="h3")
        self.download.assert_not_called()

    def test_cancel_keeps_disk_and_network_untouched(self):
        with patch.object(prep.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
            self.assertEqual(self.call("--download", "h3", reply="refvsr"), 1)
        self.download.assert_not_called()
        self.assertFalse((self.root / "base").exists())

    def test_complete_setup_never_calls_hub(self):
        for folder in prep.directories(self.root).values():
            folder.mkdir(parents=True)
            (folder / "weights.safetensors").write_bytes(b"ok")
        files = {"weights.safetensors": [2, hashlib.sha256(b"ok").hexdigest()]}
        with patch.dict(prep.FILES, h3=files, refvsr=files):
            self.assertEqual(self.call("--verify"), 0)
        self.download.assert_not_called()

    def test_dangling_destination_link_is_a_conflict(self):
        folder = self.root / "pair"
        folder.mkdir()
        try:
            (folder / "config.json").symlink_to(self.root / "other_file")
        except OSError as exc:
            self.skipTest(f"Cannot create symlinks on this system: {exc}")
        self.assertEqual(self.call("--download", "refvsr", reply="refvsr"), 1)
        self.assertTrue((folder / "config.json").is_symlink())
        self.download.assert_not_called()

    def test_unsupported_filesystem_stops_before_download(self):
        with patch.object(prep.os, "link", side_effect=OSError), \
                patch.object(prep.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)):
            with self.assertRaisesRegex(ValueError, "hard links"):
                self.call("--download", "refvsr", reply="refvsr")
        self.download.assert_not_called()

    def test_partial_pair_and_existing_file_reused(self):
        pair = self.root / "pair"
        pair.mkdir()
        (pair / "config.json").write_bytes(b"ok")
        files = {"config.json": [2, hashlib.sha1(b"blob 2\0ok").hexdigest()],
                 "adapter.safetensors": [2, hashlib.sha256(b"ok").hexdigest()]}
        with patch.dict(prep.FILES, refvsr=files):
            for _ in range(2):
                self.assertEqual(self.call("--download", "refvsr", reply="refvsr"), 0)
        self.download.assert_called_once()
        kwargs = self.download.call_args.kwargs
        self.assertEqual(kwargs["repo_id"], "TaoLiveAIGC/TaoMate-RefVSR")
        self.assertEqual(kwargs["filename"], "adapter.safetensors")
        self.assertEqual(kwargs["revision"], "06dffdc041ee5db9aa867caa725a4ac5a6c92b70")
        self.assertIs(kwargs["token"], False)
        self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
        self.assertEqual((pair / "adapter.safetensors").read_bytes(), b"ok")
        self.assertFalse((self.root / "base").exists())

    def test_h3_download_is_scoped_and_verified(self):
        files = {"processor/merges.txt": [2, hashlib.sha1(b"blob 2\0ok").hexdigest()]}
        with patch.dict(prep.FILES, h3=files):
            self.assertEqual(self.call("--download", "h3", reply="h3"), 0)
        kwargs = self.download.call_args.kwargs
        self.assertEqual(kwargs["repo_id"], "MiniMaxAI/MiniMax-H3")
        self.assertEqual(kwargs["filename"], "Ref2VA/processor/merges.txt")
        self.assertEqual(kwargs["revision"], "12253298adb81e36757eabebb81d2ba1c0cc70cc")
        self.assertEqual((self.root / "base/Ref2VA/processor/merges.txt").read_bytes(), b"ok")
        self.assertFalse((self.root / "pair").exists())

    def test_invalid_existing_files_are_preserved(self):
        self.root.joinpath("pair").mkdir()
        adapter = self.root / "pair/adapter.safetensors"
        adapter.write_bytes(b"xx")
        files = {"adapter.safetensors": [2, hashlib.sha256(b"ok").hexdigest()]}
        with patch.dict(prep.FILES, refvsr=files):
            self.assertEqual(self.call("--download", "refvsr", "--verify", reply="refvsr"), 1)
        self.assertIn("Conflict", self.output.getvalue())
        self.assertEqual(adapter.read_bytes(), b"xx")
        self.download.assert_not_called()

    def test_corrupt_download_never_reaches_target(self):
        files = {"adapter.safetensors": [2, hashlib.sha256(b"xx").hexdigest()]}
        with patch.dict(prep.FILES, refvsr=files), self.assertRaisesRegex(ValueError, "failed verification"):
            self.call("--download", "refvsr", reply="refvsr")
        self.assertEqual(list((self.root / "pair").iterdir()), [])

    def test_never_replaces_competing_file(self):
        target = self.root / "pair/adapter.safetensors"

        def competing_writer(**kwargs):
            target.write_bytes(b"someone else's file")
            return self.mock_hub(**kwargs)

        self.download.side_effect = competing_writer
        files = {"adapter.safetensors": [2, hashlib.sha256(b"ok").hexdigest()]}
        with patch.dict(prep.FILES, refvsr=files), self.assertRaises(FileExistsError):
            self.call("--download", "refvsr", reply="refvsr")
        self.assertEqual(target.read_bytes(), b"someone else's file")
