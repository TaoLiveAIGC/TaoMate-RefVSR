import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from digitalhuman_h3.model.output import H3LatentDecoder


class FakeVAE:
    vae_ratio = 16
    processor = SimpleNamespace(revert_tensor=lambda x: x)
    def to(self, *args):
        return self
    def eval(self):
        return self
    def cpu(self):
        return self
    def split_tiles(self, length, is_decoder):
        return list(range((length + 511) // 512)), [], []
    def decode_base(self, visual):
        return torch.zeros(1, 3, 5, 8, 8)


class DecodeTests(unittest.TestCase):
    def test_small_spatial_grid_avoids_empty_rank_gather(self):
        decoder = H3LatentDecoder.__new__(H3LatentDecoder)
        decoder.video_vae = FakeVAE()
        decoder.video_config = dict(latents_mean=[0]*24, latents_std=[1]*24)
        decoder.video_parallel_group = object()
        decoder.video_parallel_rank = 7
        decoder.video_parallel_world_size = 8
        decoder._video_vae_gpu_rgb24_output_enabled = False
        for latent_size, expected_world in ((16,1),(128,8)):
            with self.subTest(latent_size=latent_size), patch(
                'digitalhuman_h3.model.output.configure_bundled_video_vae_tile_parallel') as configure:
                decoder.decode_video(video_latents=torch.zeros(1,24,2,latent_size,latent_size),
                                     device=torch.device('cpu'))
                self.assertEqual(configure.call_args.kwargs['world_size'],expected_world)
                self.assertEqual(configure.call_args.kwargs['rank'],0 if expected_world==1 else 7)


if __name__ == '__main__':
    unittest.main()
