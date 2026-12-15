"""Compare one-pass AdaLN staging and grouped QKV against the original streamer."""
import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from digitalhuman_h3.distributed import ParallelContext
from digitalhuman_h3.model.architecture import MiniMaxH3Architecture
from digitalhuman_h3.model.dit import MiniMaxH3DiT
from digitalhuman_h3.model.weight_loading import _MappedAdaLNLinear, load_minimax_h3_dit_weights
from h3vsr.engine import denoise_latents
from h3vsr.weights import _InferenceLoRA


class CompactStreamingTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matched_euler_steps_and_single_load_per_block(self):
        with TemporaryDirectory() as directory:
            # On Windows the backing shards cannot be removed while a model,
            # mock cycle or failed forward's traceback still owns the mapping.
            try:
                self._check_models(directory)
            except BaseException as error:
                traceback.clear_frames(error.__traceback__)
                raise
            finally:
                gc.collect()

    def _check_models(self, directory):
        arch = MiniMaxH3Architecture(
            num_layers=2, token_refiner_num_layers=1, hidden_size=32,
            num_attention_heads=2, ffn_hidden_size=48, text_dim=16,
            timestep_input_dim=16, time_embed_hidden_size=32, time_embed_dim=16,
            adaln_out_features=18 * 32, final_adaln_out_features=2 * 32,
        )
        original, compact = [MiniMaxH3DiT.allocate("cpu", arch, stream_blocks=True).eval()
                             for _ in range(2)]
        # Put each bias in a different shard from the corresponding matrix.
        state = {k: torch.randn(t.shape, dtype=t.dtype) * .1 for k, t in original.state_dict().items()}
        for bias in (False, True):
            subset = {k: v for k, v in state.items() if k.endswith(".bias") == bias}
            save_file(subset, Path(directory) / f"shard-{bias}.safetensors")
        load_minimax_h3_dit_weights(original, directory)
        load_minimax_h3_dit_weights(compact, directory, compact_streaming=True)
        torch.testing.assert_close(compact.blocks[0].attn.qkv_proj.weight,
                                   state["blocks.0.attn.qkv_proj.weight"], rtol=0, atol=0)
        self.assertFalse(any("adaln_proj.linear" in name for name, _ in compact.blocks.named_parameters()))
        # Test both the wrapped and bare QKV projection paths.
        a, b = torch.randn(4, 32), torch.randn(3 * 2 * 128, 4)
        for model in (original, compact):
            attention = model.blocks[0].attn
            attention.qkv_proj = _InferenceLoRA(attention.qkv_proj, a, b)
            for block in model.blocks:
                block.attn.chunk_rows = block.mlp.chunk_rows = 17

        clean = torch.randn(1, 24, 2, 4, 6)
        geometry = dict(video_latent_t=2, video_latent_h=4, video_latent_w=6, audio_latent_t=8)
        for sigma, steps, refs, hd in [(.5, 2, 2, True), (.7, 1, 0, False), (.001, 2, 1, False),
                                       (.0012, 2, 1, True), (1., 2, 0, True)]:
            with self.subTest(sigma=sigma, steps=steps, refs=refs, hd=hd):
                shared = dict(
                    text_hidden=torch.randn(6, 16), text_tags=torch.ones(6, dtype=torch.long),
                    ref_blocks=[dict(kind="image", latent_h=4, latent_w=4)] * refs,
                    condition_rows=torch.randn(4 * refs, 96), audio_rows=torch.randn(16, 32),
                    hd_anchor_rows=torch.randn(12, 96) if hd else None,
                )
                args = (clean, shared, geometry, torch.device("cpu"), ParallelContext())
                baseline = denoise_latents(original, *args, sigma=sigma, steps=steps)
                with patch.object(_MappedAdaLNLinear, "_load", autospec=True,
                                  side_effect=_MappedAdaLNLinear._load) as load:
                    actual = denoise_latents(compact, *args, sigma=sigma, steps=steps)
                self.assertEqual(load.call_count, arch.num_layers)
                for block in compact.blocks:
                    self.assertIsNone(block.adaln_proj.linear._staged)
                    hits, _ = block.adaln_proj.inference_static_cache_stats()
                    self.assertGreaterEqual(hits, steps)
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
