import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import DynamicCache, Qwen3Config, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from deepspec.eval import Qwen3DFlash2Evaluator
from deepspec.modeling import Qwen3DFlash2Model
from deepspec.modeling.dflash2.loss import chunk_loss, compute_loss, position_weights, training_candidates
from deepspec.modeling.dspark.common import sample_anchor_positions
from deepspec.trainer import Qwen3DFlash2Trainer
from deepspec.utils.config import load_config


def tiny_model(target=None, **options):
    recipe = load_config("config/dflash2/dflash2_qwen3_8_27b_4k.py")
    args = recipe.model
    args.update(num_draft_layers=1, target_layer_ids=[0, 1], num_anchors=2, loss_chunk_anchors=1,
                mask_token_id=31, selector_rank=4, top_k=3, conv_group_size=4)
    args.update(options)
    if target is None:
        target = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=3,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=32)
    trainer = object.__new__(recipe.train.trainer_cls)
    model = trainer._build_draft_model(target_config=target, model_args=args)
    model.set_embedding_head_trainable(False)
    return model


class TestDFlash2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)

    def test_online_hybrid_trainer_and_greedy_evaluator(self):
        target = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=24, head_dim=8,
            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=1,
            linear_num_value_heads=2, rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                "partial_rotary_factor": 1., "mrope_section": [1, 1, 2]},
        )).eval()
        trainer = object.__new__(Qwen3DFlash2Trainer)
        model = tiny_model(target=target.config)
        trainer.model = trainer.draft_model = model
        model.initialize_embeddings_and_head(embed_tokens=target.get_input_embeddings(),
                                             lm_head=target.get_output_embeddings())
        trainer.target_backbone = target.base_model
        trainer.precision_dtype = torch.float32
        ids = torch.randint(0, 30, (1, 16))
        batch = trainer._prepare_training_batch(dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                                                    loss_mask=torch.ones_like(ids)))
        with torch.compiler.set_stance("force_eager"):
            loss = trainer.run_batch(batch)
            loss.backward()
        self.assertTrue(torch.isfinite(loss))
        evaluator = object.__new__(Qwen3DFlash2Evaluator)
        evaluator.draft_model, evaluator.target_model = model.eval(), target
        evaluator.confidence_head_recorder = None
        evaluator.args = SimpleNamespace(max_new_tokens=10, temperature=0., confidence_threshold=0.)
        model.set_attn_implementation("sdpa")
        with torch.no_grad():
            greedy = ids[:, :4]
            for _ in range(10):
                greedy = torch.cat((greedy, target(greedy).logits[:, -1].argmax(-1, keepdim=True)), dim=1)
            result = evaluator.generate_one_sample(input_ids=ids[:, :4], stop_token_ids=None)
        torch.testing.assert_close(result.output_ids, greedy)

    def test_candidates_tv_and_shared_dpace(self):
        model = tiny_model(selector_tv_weight=1, position_weighting="dpace")
        hidden = torch.randn(1, 1, 3, 16, requires_grad=True)
        teacher = torch.randn_like(hidden)
        prev = torch.tensor([[[1, 2, 3]]])
        valid = torch.tensor([[[True, True, False]]])
        unary = model.compute_logits(hidden)
        ranked = unary.detach().argsort(-1, descending=True)
        labels = ranked[..., 0].clone()
        labels[..., 1] = ranked[..., 1, -1]
        original = ranked[..., :3]
        p = unary.softmax(-1)
        q = model.compute_logits(teacher).softmax(-1)
        py = p.gather(-1, labels[..., None]).squeeze(-1)
        a, b, _ = ((py.detach() + 1) / 2).unbind(-1)
        weights = torch.stack((a + a * b, a * b, 0 * b), -1)
        for policy in ("replace", "strict"):
            model.config.selector_miss_policy = policy
            ids, index, hit = training_candidates(original, labels, policy)
            self.assertEqual(hit.tolist(), [[[True, False, True]]])
            scores = model.selector(unary, hidden, prev, ids).softmax(-1)
            qs = q.gather(-1, ids)
            qs = qs / qs.sum(-1, keepdim=True)
            sw = weights * hit if policy == "strict" else weights
            expected = torch.stack((
                (-py.log() * weights).sum(),
                (0.5 * (p - q).abs().sum(-1) * weights).sum(),
                (-scores.gather(-1, index[..., None]).squeeze(-1).log() * sw).sum(),
                (0.5 * (scores - qs).abs().sum(-1) * sw).sum(),
            ))
            with patch.object(model, "compute_logits", wraps=model.compute_logits) as project:
                outputs = chunk_loss(model, hidden, teacher, prev, labels, valid)
                terms, stats, slot_stats = outputs
            self.assertEqual([call.args[0].ndim for call in project.call_args_list], [2, 2])
            torch.testing.assert_close(terms, expected)
            torch.testing.assert_close(stats[0], weights.sum())
            torch.testing.assert_close(stats[3], (q.gather(-1, original).sum(-1) * valid).sum())
            weighted_l1 = ((p - q).abs().sum(-1) * weights).sum()
            expected_loss = (0.1 * expected[0] + 0.9 * weighted_l1 + expected[2] + expected[3]) / weights.sum()
            self.assertFalse(slot_stats.requires_grad)
            torch.testing.assert_close(compute_loss(outputs, model.config), expected_loss)
        self.assertFalse(position_weights(-py.log(), valid, model.config).requires_grad)

    def test_all_misses_empty_masks_and_tv_switch(self):
        model = tiny_model(selector_miss_policy="strict", draft_tv_weight=0)
        hidden = torch.randn(1, 1, 3, 16, requires_grad=True)
        labels = model.compute_logits(hidden).detach().argmin(-1)
        for active in (True, False):
            valid = torch.full_like(labels, active, dtype=torch.bool)
            outputs = chunk_loss(model, hidden, None, labels, labels, valid)
            terms, stats, _ = outputs
            self.assertEqual(terms[1:].tolist(), [0, 0, 0])
            self.assertEqual(stats[1].item(), 0)
            loss = compute_loss(outputs, model.config)
            loss.backward()
            self.assertEqual(model.selector.projection.weight.grad.abs().max().item(), 0)
            self.assertEqual(hidden.grad.norm().item() > 0, active)
            hidden.grad.zero_()
        model.config.draft_ce_weight = 0
        model.config.selector_tv_weight = 1
        model.config.selector_ce_weight = 0
        model.config.selector_miss_policy = "replace"
        outputs = chunk_loss(model, hidden, torch.randn_like(hidden), labels, labels, ~valid)
        compute_loss(outputs, model.config).backward()
        self.assertGreater(model.selector.projection.weight.grad.norm().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cached_vocab_loss_and_gradients(self):
        from deepspec.modeling.mtp.fused_loss import BlockTeacherProjection

        # Cross a Triton tile boundary and include a partially masked block.
        target = Qwen3Config(hidden_size=16, intermediate_size=24, num_hidden_layers=3,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=8, vocab_size=1031)
        model = tiny_model(target, selector_tv_weight=0.5).cuda().bfloat16()
        hidden = torch.randn(2, 2, 7, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        source = torch.randn(2, 10, 16, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(7, device="cuda").expand(2, 2, -1)
        cache = BlockTeacherProjection(model.lm_head, source, positions)
        self.assertEqual(cache.logits.size(0), 14)
        teacher = source[torch.arange(2, device="cuda")[:, None, None], positions]
        previous = torch.randint(1031, (2, 2, 7), device="cuda")
        labels = model.compute_logits(hidden).detach().argmax(-1)
        labels[..., 1::2] = (labels[..., 1::2] + 11) % 1031
        valid = torch.ones_like(labels, dtype=torch.bool)
        valid[:, 0, -3:] = False
        for weighting in ("dpace", "fixed_exp"):
            model.config.position_weighting = weighting
            for policy in ("strict", "replace"):
                model.config.selector_miss_policy = policy
                results = []
                for targets, rows in ((teacher, None), (cache, cache.rows)):
                    terms, stats, slots = chunk_loss(model, hidden, targets, previous, labels, valid,
                                                     teacher_rows=rows)
                    weights = terms.new_tensor([0.3, 0.8, 0.6, 0.5])
                    grads = torch.autograd.grad(terms @ weights / stats[0], (hidden, *model.selector.parameters()))
                    results.append((terms, stats, slots, grads))
                torch.testing.assert_close(results[0][:3], results[1][:3], atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(results[0][3], results[1][3], atol=1e-4, rtol=0.02)

    def test_fixed_decay_and_global_weight_denominator(self):
        model = tiny_model(position_weighting="fixed_exp", loss_decay_gamma=2)
        self.assertEqual(model.config.draft_tv_weight, 1.8)
        valid = torch.tensor([[[True, True, False]]])
        actual = position_weights(torch.zeros_like(valid).float(), valid, model.config)
        expected = torch.exp(-torch.arange(3).float()/2) * valid
        torch.testing.assert_close(actual, expected)
        terms = torch.tensor([2., 4., 3., 0.], requires_grad=True)
        stats = torch.tensor([2., 1., 2., 0.])
        with patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.get_world_size", return_value=2), \
             patch("torch.distributed.all_reduce", side_effect=lambda weight: weight.add_(4)):
            loss = compute_loss((terms, stats, torch.zeros(3, 7)), model.config)
        torch.testing.assert_close(loss, torch.tensor(10.4 / 3))
        loss.backward()
        torch.testing.assert_close(terms.grad, torch.tensor([0.1, 1.8, 1., 0.]) / 3)

    def test_padding_buckets_preserve_sampled_anchors(self):
        mask = torch.zeros(2, 145)
        for valid_tokens, expected_width in [(0, 64), (4, 64), (66, 128), (144, 130)]:
            mask[1, :valid_tokens] = 1
            args = dict(seq_len=mask.size(1), loss_mask=mask, num_anchors=130, device=mask.device)
            torch.manual_seed(42)
            anchors, keep = sample_anchor_positions(**args)
            torch.manual_seed(42)
            trimmed, trimmed_keep = sample_anchor_positions(**args, padding_multiple=64)
            self.assertEqual(trimmed.size(1), expected_width)
            torch.testing.assert_close(trimmed, anchors[:, :expected_width])
            torch.testing.assert_close(trimmed_keep, keep[:, :expected_width])
            self.assertFalse(keep[:, expected_width:].any())

    def test_trimmed_blocks_and_larger_chunks_preserve_loss_and_gradients(self):
        model = tiny_model(num_anchors=70, selector_tv_weight=1.0)
        ids = torch.randint(0, 30, (2, 20))
        context = torch.randn(2, 20, 32)
        last = torch.randn(2, 20, 16)
        mask = torch.ones_like(ids)
        mask[0] = 0
        results = []
        with torch.compiler.set_stance("force_eager"):
            for padding, chunk in [(None, 8), (64, 64)]:
                model.zero_grad(set_to_none=True)
                model.anchor_padding_multiple = padding
                model.config.loss_chunk_anchors = chunk
                torch.manual_seed(42)
                outputs = model(ids, context, mask, last)
                compute_loss(outputs, model.config).backward()
                gradients = [p.grad.clone() for p in model.parameters() if p.requires_grad]
                results.append((*outputs, gradients))
        torch.testing.assert_close(*results, atol=2e-5, rtol=1e-5)

    def test_trainer_slots_checkpoint_and_cached_proposal(self):
        model = tiny_model(selector_tv_weight=0.5)
        ids = torch.randint(0, 30, (1, 18))
        context = torch.randn(1, 18, 32)
        last = torch.randn(1, 18, 16)
        mask = torch.ones_like(ids)
        anchors = torch.tensor([[3, 9]])
        keep = torch.ones_like(anchors, dtype=torch.bool)
        for layer in model.layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                with torch.no_grad():
                    conv.delta_weight.normal_(std=0.02)
        with patch("deepspec.modeling.dspark.qwen3.modeling.sample_anchor_positions", return_value=(anchors, keep)), torch.compiler.set_stance("force_eager"):
            full = model._training_blocks(ids, context, mask)[0].reshape(1, 2, 8, 16)
            label_pos = anchors[..., None] + torch.arange(1, 8)
            expected = chunk_loss(model, full[:, :, 1:], last[0, label_pos-1], ids[0, label_pos-1],
                                  ids[0, label_pos], torch.ones_like(label_pos, dtype=torch.bool))
            actual = model(ids, context, mask, last)
            torch.testing.assert_close(actual, expected)
            compute_loss(actual, model.config).backward()
            self.assertGreater(model.layers[0].self_attn.q_proj.weight.grad.norm().item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            model = Qwen3DFlash2Model.from_pretrained(directory, attn_implementation="sdpa")
        evaluator = object.__new__(Qwen3DFlash2Evaluator)
        evaluator.draft_model = model.eval()
        evaluator.args = SimpleNamespace(temperature=0.7, confidence_threshold=0.0)
        cache = DynamicCache()
        positions = torch.arange(24)[None]
        for block, start in enumerate(anchors[0].tolist()):
            state = SimpleNamespace(target_hidden_states=context[:, cache.get_seq_length():start],
                                    past_key_values_draft=cache)
            with patch.object(model, "compute_logits", wraps=model.compute_logits) as compute:
                proposal = evaluator._propose(context=state, output_ids=ids, position_ids=positions, start=start)
            hidden = full[:, block, 1:]
            torch.testing.assert_close(compute.call_args.args[0], hidden, atol=2e-5, rtol=1e-4)
            base = model.compute_logits(hidden)
            previous = ids[:, start]
            for slot in range(7):
                candidates = base[:, slot].topk(model.config.selector_top_k).indices
                scores = model.selector(base[:, slot], hidden[:, slot], previous, candidates)
                probs = torch.zeros_like(base[:, slot]).scatter(
                    -1, candidates, (scores / evaluator.args.temperature).softmax(-1))
                torch.testing.assert_close(proposal.draft_probs[:, slot], probs)
                previous = proposal.verify_input_ids[:, slot+1]
                self.assertTrue(candidates.eq(previous[:, None]).any())
            self.assertEqual(proposal.draft_token_count, 7)
            self.assertEqual(cache.get_seq_length(), start)
            self.assertEqual(proposal.verify_input_ids[0, 0], ids[0, start])


if __name__ == "__main__":
    unittest.main()
