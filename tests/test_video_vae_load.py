import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from digitalhuman_h3.model import components


class VideoVaeLoadingTests(unittest.TestCase):
    def load(self, state):
        def from_pretrained(root):
            self.assertEqual(root, str(Path.cwd()))
            probe = torch.full((2, 2), 42.0)
            nn.init.xavier_uniform_(probe)
            self.assertTrue(torch.all(probe == 42.0))
            model = nn.Linear(2, 1)
            model.register_buffer("inv_freq", torch.arange(3).float(), persistent=False)
            model.load_state_dict(state, strict=True)
            return model

        module = SimpleNamespace(
            get_parallel_state=dict,
            MiniMaxH3VideoVAE=SimpleNamespace(from_pretrained=from_pretrained),
        )
        with patch.object(components, "_component_package", return_value=module):
            return components.load_bundled_video_vae(".")

    def test_strict_weights_and_computed_buffers(self):
        init = nn.init.xavier_uniform_
        state = {"weight": torch.tensor([[1.5, -2.0]]), "bias": torch.tensor([0.25])}
        model = self.load(state)
        self.assertIs(nn.init.xavier_uniform_, init)
        torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
        torch.testing.assert_close(model.inv_freq, torch.tensor([0.0, 1.0, 2.0]))

    def test_missing_parameter_fails_and_restores_initializers(self):
        init = nn.init.xavier_uniform_
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            self.load({"weight": torch.ones(1, 2)})
        self.assertIs(nn.init.xavier_uniform_, init)


if __name__ == "__main__":
    unittest.main()
