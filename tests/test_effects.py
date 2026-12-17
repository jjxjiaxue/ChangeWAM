import json
from pathlib import Path
import unittest

import torch

from changewam.effects import (
    ReciprocalActionEffect,
    _reciprocal_action_cache_forward,
    reciprocal_attention_mask,
)
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.mot import MoT


class CachedInferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)

        def expert(hidden):
            return ActionDiT(hidden, 7, 72, 16, 8, 1e-6, 2, 12, 3, False)

        self.video = expert(36)
        self.action = expert(24)
        self.mot = MoT(dict(video=self.video, action=self.action),
                       mot_checkpoint_mixed_attn=False).eval()
        path = Path(__file__).resolve().parents[1] / "configs/libero.json"
        self.config = json.loads(path.read_text())["reciprocal_effect"]
        self.config.update(effect_width=16, bridge_layers=2)
        self.module = ReciprocalActionEffect(24, 36, 3, **self.config).eval()
        self.video_tokens = torch.randn(1, 8, 36)
        self.video_freqs = torch.ones(8, 1, 6, dtype=torch.complex64)
        self.video_tmod = torch.randn(1, 8, 6, 36)
        self.context = torch.randn(1, 3, 16)
        self.context_mask = torch.tensor([[True, True, False]])
        self.noisy_action = torch.randn(1, 32, 7)

    def action_pre(self, timestep=500.0):
        pre = self.action.pre_dit(self.noisy_action, torch.tensor([timestep]),
                                  self.context, self.context_mask)
        return self.module.append(self.action, pre)

    def test_cached_attention_mask(self):
        mask = reciprocal_attention_mask(8, 40, 4, 8, "cpu")
        groups = [slice(0, 4), slice(4, 8), slice(8, 40), slice(40, 48)]
        expected = [
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 0, 1, 1],
        ]
        for row, query in enumerate(groups):
            for column, key in enumerate(groups):
                self.assertTrue((mask[query, key] == bool(expected[row][column])).all())

    def test_effect_token_offsets(self):
        before = self.action.pre_dit(self.noisy_action, torch.tensor([200.0]),
                                     self.context, self.context_mask)
        after = self.module.append(self.action, before)
        self.assertEqual(after["tokens"].shape, (1, 40, 24))
        self.assertEqual(after["t_mod"].shape, (1, 40, 6, 24))
        indices = torch.tensor([3, 7, 11, 15, 19, 23, 27, 31])
        expected = self.action.freqs.index_select(0, indices).view(8, 1, -1)
        torch.testing.assert_close(after["freqs"][-8:], expected)

    @torch.inference_mode()
    def test_cached_action_feedback(self):
        pre = self.action_pre(0.0)
        mask = reciprocal_attention_mask(8, 40, 4, 8, "cpu")
        cache = self.mot.prefill_video_cache(
            video_tokens=self.video_tokens, video_freqs=self.video_freqs,
            video_t_mod=self.video_tmod, video_context_payload=None,
            video_attention_mask=mask[:8, :8])
        args = dict(action_tokens=pre["tokens"], action_freqs=pre["freqs"],
            action_t_mod=pre["t_mod"], action_context_payload=dict(
                context=pre["context"], mask=pre["context_mask"]),
            video_kv_cache=cache, attention_mask=mask, video_seq_len=8)
        reference = self.mot.forward_action_with_video_cache(**args)
        state = dict(action_timestep=torch.tensor([0.0]))
        zero = _reciprocal_action_cache_forward(self.mot, self.module, state, **args)
        # Splitting the attention changes FP32 rounding.
        tolerance = 1e-6
        torch.testing.assert_close(zero, reference, rtol=0, atol=tolerance)
        self.module.action_raw_gates.fill_(0.5)
        opened = _reciprocal_action_cache_forward(self.mot, self.module, state, **args)
        self.assertFalse(torch.allclose(opened[:, :32], reference[:, :32], rtol=0, atol=tolerance))

    def test_rejects_mismatched_checkpoint_config(self):
        other = ReciprocalActionEffect(24, 36, 3, **dict(self.config, action_max_gate=0.2))
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            other.load_state_dict(self.module.state_dict())


if __name__ == "__main__":
    unittest.main()
