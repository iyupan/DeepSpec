import unittest

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from deepspec.eval.base_evaluator import QwenHybridVerifyCache


class TestQwenHybridVerifyCache(unittest.TestCase):
    @torch.inference_mode()
    def test_rejection_restores_both_cache_types(self):
        torch.manual_seed(19)
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                             "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2]},
        )
        model = Qwen3_5ForCausalLM(config).eval()
        prefix = torch.tensor([[1, 2, 3, 4]])
        block = torch.tensor([[5, 6, 7]])
        for accepted in (1, 2, 3):
            with self.subTest(accepted=accepted):
                cache = QwenHybridVerifyCache(config=config)
                model(prefix, past_key_values=cache, use_cache=True)
                snapshot = cache.snapshot()
                self.assertEqual(len(snapshot), 1)
                model(block, past_key_values=cache, use_cache=True)
                start = prefix.shape[1]
                if accepted < block.shape[1]:
                    positions = torch.arange(start, start + accepted).unsqueeze(0)
                    cache.replay_accepted(model, snapshot, block[:, :accepted], positions, start)
                next_input = torch.tensor([[8]])
                actual = model(next_input, past_key_values=cache, use_cache=True)
                committed = torch.cat((prefix, block[:, :accepted], next_input), dim=1)
                reference = model(committed, use_cache=True)
                torch.testing.assert_close(actual.logits[:, -1], reference.logits[:, -1])
                actual_state = cache.layers[0]
                reference_state = reference.past_key_values.layers[0]
                torch.testing.assert_close(actual_state.conv_states, reference_state.conv_states)
                torch.testing.assert_close(actual_state.recurrent_states, reference_state.recurrent_states)
                self.assertEqual(cache.get_seq_length(), committed.shape[1])
