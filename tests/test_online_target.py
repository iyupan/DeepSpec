import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3Model

from deepspec.data import ConversationCollator
from deepspec.modeling.target_hidden import _bounded_delta_rule
from deepspec.trainer.base_trainer import BaseTrainer


class TestOnlineTarget(unittest.TestCase):
    def test_online_features_and_gradients(self):
        config = Qwen3Config(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
            head_dim=8, max_position_embeddings=64,
        )
        teacher = Qwen3Model(config).eval()
        trainer = SimpleNamespace(
            target_backbone=teacher,
            draft_model=SimpleNamespace(target_layer_ids=[-1, 0, 1]),
            precision_dtype=torch.float32,
        )
        batch = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
        result = BaseTrainer._prepare_training_batch(trainer, batch)
        with torch.no_grad():
            ref = teacher(**batch, use_cache=False, output_hidden_states=True)
        torch.testing.assert_close(result["target_hidden_states"], torch.cat(ref.hidden_states[:3], -1))
        torch.testing.assert_close(result["target_last_hidden_states"], ref.last_hidden_state)
        self.assertFalse(result["target_hidden_states"].requires_grad)
        self.assertFalse(result["target_last_hidden_states"].requires_grad)
        head = torch.nn.Linear(16, 1)
        head(result["target_last_hidden_states"]).sum().backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        trainer.target_backbone = None
        self.assertIs(BaseTrainer._prepare_training_batch(trainer, batch), batch)

    def test_segmented_delta_rule_carries_state_across_blocks(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

        torch.manual_seed(13)
        q, k, v = torch.randn(3, 2, 139, 2, 8).unbind()
        options = dict(
            g=-torch.rand(2, 139, 2), beta=torch.rand(2, 139, 2),
            initial_state=torch.randn(2, 2, 8, 8), use_qk_l2norm_in_kernel=True,
        )
        for return_state in (False, True):
            with self.subTest(return_state=return_state):
                ref, ref_state = torch_chunk_gated_delta_rule(
                    q, k, v, output_final_state=return_state, **options,
                )
                actual, state = _bounded_delta_rule(
                    q, k, v, kernel=torch_chunk_gated_delta_rule, segment_length=64,
                    output_final_state=return_state, **options,
                )
                torch.testing.assert_close(actual, ref)
                torch.testing.assert_close(state, ref_state)

    def test_short_examples_keep_rank_batch_size(self):
        collator = ConversationCollator(None, "qwen", 128, 14, keep_batch_size=True)
        features = [
            {"input_ids": torch.ones(n, dtype=torch.long),
             "attention_mask": torch.ones(n), "loss_mask": torch.ones(n)}
            for n in (15, 3)
        ]
        with patch("deepspec.data.target_cache_dataset.preprocess_record",
                   side_effect=lambda record, **kwargs: record):
            batch = collator(features)
            self.assertEqual(batch["loss_mask"].sum(1).tolist(), [15, 0])
            self.assertEqual(collator(features[1:])["input_ids"].shape, (1, 3))
