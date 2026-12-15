"""Small CPU checkpoints exercise both loaders and the real full-clip Euler loop."""
from functools import wraps
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import traceback
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from digitalhuman_h3.distributed import ParallelContext
from digitalhuman_h3.model import text_encoder
from digitalhuman_h3.model.architecture import MiniMaxH3Architecture
from digitalhuman_h3.model.dit import MiniMaxH3DiT
from digitalhuman_h3.model.weight_loading import load_minimax_h3_dit_weights
from h3vsr.cli import main
from h3vsr.engine import denoise_latents
from h3vsr.weights import _InferenceLoRA


def _checkpoint_test(check):
    """Keep mapped weights alive through inference, then release them before unlinking."""
    @wraps(check)
    def run(self):
        with TemporaryDirectory() as directory:
            try:
                check(self, directory)
            except BaseException as error:
                # A traceback can keep loaded models and mock call arguments alive
                # after the test function returns. Windows refuses to unlink them.
                pending, seen = [error], set()
                while pending:
                    exc = pending.pop()
                    if exc is not None and id(exc) not in seen:
                        seen.add(id(exc))
                        traceback.clear_frames(exc.__traceback__)
                        pending.extend((exc.__context__, exc.__cause__))
                raise
            finally:
                gc.collect()

    return run


class OffloadTests(unittest.TestCase):
    @_checkpoint_test
    @torch.inference_mode()
    def test_dit_full_sequence_and_adapter(self, directory):
        arch = MiniMaxH3Architecture(
            num_layers=2, token_refiner_num_layers=1, hidden_size=32,
            num_attention_heads=2, ffn_hidden_size=48, text_dim=16,
            timestep_input_dim=16, time_embed_hidden_size=32, time_embed_dim=16,
            adaln_out_features=18 * 32, final_adaln_out_features=2 * 32,
        )
        resident = MiniMaxH3DiT.allocate("cpu", arch)
        streamed = MiniMaxH3DiT.allocate("cpu", arch, stream_blocks=True)
        self.assertTrue(all(p.is_meta for p in streamed.blocks.parameters()))
        state = {k: torch.randn_like(v) * .1 for k, v in resident.state_dict().items()}
        save_file(state, Path(directory) / "model.safetensors")
        a, b = torch.randn(4, 32), torch.randn(96, 4)
        for model in (resident, streamed):
            load_minimax_h3_dit_weights(model, directory)
            for block in model.blocks:
                block.mlp.fc1 = _InferenceLoRA(block.mlp.fc1, a, b)
        self.assertFalse(any(p.is_meta for p in streamed.parameters()))
        clean = torch.randn(1, 24, 2, 4, 6)
        shared = dict(
            text_hidden=torch.randn(3, 16), text_tags=torch.ones(3, dtype=torch.long),
            ref_blocks=[dict(kind="image", latent_h=4, latent_w=4)],
            condition_rows=torch.randn(4, 96), audio_rows=torch.randn(16, 32),
            hd_anchor_rows=torch.randn(12, 96),
        )
        geometry = dict(video_latent_t=2, video_latent_h=4, video_latent_w=6, audio_latent_t=8)
        args = (clean, shared, geometry, torch.device("cpu"), ParallelContext())
        baseline = denoise_latents(resident, *args, sigma=.5, steps=2)
        for block in streamed.blocks:
            block.attn.chunk_rows = block.mlp.chunk_rows = 17  # include a partial final chunk
        before = list(streamed.blocks.parameters()) + list(streamed.blocks.buffers())
        with patch("torch.func.functional_call", wraps=torch.func.functional_call) as call:
            actual = denoise_latents(streamed, *args, sigma=.5, steps=2)
        self.assertEqual(call.call_count, 2 * arch.num_layers)
        self.assertIn("mlp.fc1.lora_b", call.call_args.args[1])
        after = list(streamed.blocks.parameters()) + list(streamed.blocks.buffers())
        self.assertEqual([id(t) for t in before], [id(t) for t in after])
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    @_checkpoint_test
    @patch.object(text_encoder, "HIDDEN_SIZE", 32)
    @patch.object(text_encoder, "SELECTED_LANGUAGE_LAYERS", 2)
    @torch.inference_mode()
    def test_qwen_image_and_text(self, directory):
        config_type = text_encoder._transformers_qwen_symbols()[0]
        config = config_type(
            text_config=dict(hidden_size=32, vocab_size=128, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=16, rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3])),
            vision_config=dict(hidden_size=32, depth=1, intermediate_size=64, num_heads=2,
                               num_position_embeddings=16, out_hidden_size=32, deepstack_visual_indexes=[0]),
            image_token_id=125, video_token_id=126, vision_start_token_id=123, vision_end_token_id=124,
        )
        allocate = text_encoder.MiniMaxH3TextEncoder.allocate
        config.save_pretrained(directory)
        resident = allocate(directory, device="cpu")
        streamed = allocate(directory, device="cpu", stream_blocks=True)
        self.assertTrue(all(p.is_meta for p in streamed.model.language_model.layers.parameters()))
        state = {k: torch.randn_like(v) * .1 for k, v in resident.state_dict().items()}
        save_file(state, Path(directory) / "model.safetensors")
        index = {"weight_map": dict.fromkeys(state, "model.safetensors")}
        (Path(directory) / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
        for model in (resident, streamed):
            text_encoder.load_minimax_h3_text_weights(model, directory)
        self.assertFalse(any(p.is_meta for p in streamed.parameters()))
        inputs = dict(input_ids=torch.tensor([1, 123, 125, 124, 2]), pixel_values=torch.randn(4, 1536),
                      image_grid_thw=torch.tensor([[1, 2, 2]]))
        baseline = resident.encode_ids(**inputs)
        with patch("torch.func.functional_call", wraps=torch.func.functional_call) as call:
            actual = streamed.encode_ids(**inputs)
        self.assertEqual(call.call_count, 2)
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    def test_low_vram_uses_one_rank(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True), \
                patch("h3vsr.cli.subprocess.run") as launch, patch("h3vsr.pipeline.restore") as restore:
            root = Path(directory)
            (root / "Ref2VA").mkdir()
            for file in ("adapter.safetensors", "upsampler.safetensors", "clip.mp4"):
                (root / file).touch()
            (root / "config.json").write_text("{}")
            args = ["--input", str(root / "clip.mp4"), "--output", str(root / "out.mp4"),
                    "--model-root", directory, "--weights", directory, "--prompt", "details"]
            main(args)
            self.assertIn("--nproc-per-node=8", launch.call_args.args[0])
            main(args + ["--low-vram"])
            restore.assert_called_once()
            self.assertTrue(restore.call_args.args[0].low_vram)
            main(args + ["--tp", "1", "--ulysses", "1"])
            self.assertFalse(restore.call_args.args[0].low_vram)
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                main(args + ["--low-vram", "--tp", "2"])
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(restore.call_count, 2)
