import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from deepspec.eval.dspark.evaluator import Qwen3DMTP7Evaluator
from deepspec.modeling.dflash2.loss import chunk_loss
from deepspec.modeling.dmtp import Qwen3DMTP7Model
from deepspec.modeling.dmtp.loss import compute_dmtp7_loss
from deepspec.modeling.dmtp.qwen3.modeling import SlotConv
from deepspec.trainer.ckpt_manager import load_resume_draft_model
from deepspec.utils.config import load_config, parse_opts_to_config


def tiny_model(**overrides):
    recipe = load_config("config/dmtp7/dmtp7_qwen3_8_27b.py")
    args = recipe.model
    args.update(target_layer_ids=[0, 1], num_draft_layers=2, num_anchors=12,
                mask_token_id=47, conv_group_size=8, markov_rank=4)
    args.update(overrides)
    target = Qwen3Config(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=8, num_hidden_layers=3, vocab_size=48)
    trainer = object.__new__(recipe.train.trainer_cls)
    model = trainer._build_draft_model(target_config=target, model_args=args)
    model.set_embedding_head_trainable(False)
    return model, args, target


class TestDMTP7(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)

    def test_sandwich_norm_order_gradients_and_reload(self):
        model, _, _ = tiny_model(sandwich_norm=True)
        layer = model.layers[0]
        with torch.no_grad():
            for conv in (layer.attention_conv, layer.mlp_conv):
                conv.delta_weight.normal_(0, 0.02)
        hidden = torch.randn(2, 14, 16)
        # A deterministic attention stub isolates the two residual branches.
        def attend(hidden_states, **kwargs):
            return hidden_states.tanh(), None

        with patch.object(layer.self_attn, "forward", side_effect=attend):
            result = layer(hidden, target_hidden_states=None)
        prepared, coeff = layer.attention_conv.prepare(layer.input_layernorm(hidden))
        update = layer.attention_conv.finish(prepared.tanh(), coeff)
        middle = hidden + F.rms_norm(update, (16,), eps=model.config.rms_norm_eps) * 0.04364
        prepared, coeff = layer.mlp_conv.prepare(layer.post_attention_layernorm(middle))
        update = layer.mlp_conv.finish(layer.mlp(prepared), coeff)
        expected = middle + F.rms_norm(update, (16,), eps=model.config.rms_norm_eps) * 0.03086
        torch.testing.assert_close(result, expected)
        result.square().mean().backward()
        for norm in (layer.attention_output_norm, layer.mlp_output_norm):
            self.assertGreater(norm.weight.grad.abs().sum().item(), 0)
            with torch.no_grad():
                norm.weight.add_(0.15)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = Qwen3DMTP7Model.from_pretrained(directory)
            self.assertTrue(loaded.config.sandwich_norm)
            for name, param in model.named_parameters():
                torch.testing.assert_close(loaded.get_parameter(name), param)
            Path(directory, "training_state.rank0.pt").touch()
            disabled, _, _ = tiny_model()
            with self.assertRaisesRegex(ValueError, "sandwich_norm"):
                load_resume_draft_model(resume_checkpoint_dir=directory, draft_model=disabled,
                                        device="cpu", precision_dtype=torch.float32, global_rank=0)

        # Checkpoints written before this feature have no flag or extra parameters.
        del model.config.sandwich_norm
        legacy = Qwen3DMTP7Model(model.config)
        current, _, _ = tiny_model()
        current.load_state_dict(legacy.state_dict(), strict=True)
        self.assertFalse(any("output_norm" in key for key in legacy.state_dict()))

    def test_fsdp_excludes_only_frozen_vocab_tables_in_no_shard(self):
        recipe = load_config("config/dmtp7/dmtp7_qwen3_8_27b_4k.py")
        trainer = object.__new__(recipe.train.trainer_cls)
        trainer.args = recipe
        model, _, _ = tiny_model()
        with patch("deepspec.trainer.base_trainer.BaseTrainer._wrap_with_fsdp") as wrap:
            trainer._wrap_with_fsdp(model)
            wrap.assert_called_with(model, ignored_modules=[model.embed_tokens, model.lm_head])
            model.lm_head.requires_grad_(True)
            trainer._wrap_with_fsdp(model)
            wrap.assert_called_with(model, ignored_modules=[model.embed_tokens])
            recipe.train.sharding_strategy = "full_shard"
            trainer._wrap_with_fsdp(model)
            wrap.assert_called_with(model, ignored_modules=None)
            recipe.train.sharding_strategy = "no_shard"
            recipe.train.fsdp_ignore_frozen_vocab = False
            trainer._wrap_with_fsdp(model)
            wrap.assert_called_with(model, ignored_modules=None)

    def test_sandwich_recipe_overrides(self):
        for suffix in ("", "_4k"):
            path = f"config/dmtp7/dmtp7_qwen3_8_27b{suffix}.py"
            default = parse_opts_to_config([], load_config(path))
            enabled = parse_opts_to_config(["model.sandwich_norm=1"], load_config(path))
            self.assertEqual(enabled.exp_name, default.exp_name + "_sandwich")
            self.assertNotEqual(enabled.logging.checkpoint_dir, default.logging.checkpoint_dir)
            slot_opt = ["model.slot_input_norm=true"]
            slot = parse_opts_to_config(slot_opt, load_config(path))
            self.assertEqual(slot.exp_name, default.exp_name + "_slot_input_norm")
            both = parse_opts_to_config(slot_opt + ["model.sandwich_norm=1"], load_config(path))
            self.assertEqual(both.exp_name, enabled.exp_name + "_slot_input_norm")
            overrides = ["model.sandwich_norm=true", "exp_name=custom"]
            self.assertEqual(parse_opts_to_config(overrides, load_config(path)).exp_name, "custom")
            overrides.append("model.sandwich_norm=false")
            self.assertFalse(parse_opts_to_config(overrides, load_config(path)).model.sandwich_norm)
        with self.assertRaises(ValueError):
            tiny_model(sandwich_norm="invalid")

    def test_shared_slot_input_norm(self):
        model, _, _ = tiny_model(slot_input_norm=True)
        hidden = model.config.hidden_size
        first = torch.randn(2, 3, hidden, requires_grad=True)
        mask = model.embed_tokens.weight[model.mask_token_id].expand(2, 3, 6, hidden)
        raw = torch.cat((first.unsqueeze(2), mask), dim=2).flatten(1, 2)
        actual = model._slot_inputs(first)
        expected = F.rms_norm(raw, (hidden,), eps=model.config.rms_norm_eps) * 0.002
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        self.assertGreater(model.slot_input_norm.weight.grad.abs().sum().item(), 0)
        self.assertGreater(first.grad.abs().sum().item(), 0)

        with tempfile.TemporaryDirectory() as directory:
            with torch.no_grad():
                model.slot_input_norm.weight.fill_(0.007)
            model.save_pretrained(directory)
            loaded = Qwen3DMTP7Model.from_pretrained(directory)
            torch.testing.assert_close(loaded._slot_inputs(first), model._slot_inputs(first))
            Path(directory, "training_state.rank0.pt").touch()
            disabled, _, _ = tiny_model()
            with self.assertRaisesRegex(ValueError, "slot_input_norm"):
                load_resume_draft_model(resume_checkpoint_dir=directory, draft_model=disabled,
                                        device="cpu", precision_dtype=torch.float32, global_rank=0)
        del disabled.config.slot_input_norm
        legacy = Qwen3DMTP7Model(disabled.config)
        legacy.load_state_dict(disabled.state_dict(), strict=True)
        torch.testing.assert_close(legacy._slot_inputs(first), disabled._slot_inputs(first))

    def test_selector_trainer_seven_slots_and_proposal_after_reload(self):
        model, args, _ = tiny_model(use_selector=True, top_k=4, selector_rank=8,
                                    selector_tv_weight=0.35, loss_chunk_anchors=1)
        self.assertIsNone(model.markov_head)
        self.assertIsNone(model.confidence_head)
        batch = dict(input_ids=torch.randint(47, (1, 18)), loss_mask=torch.ones(1, 18),
                     target_hidden_states=torch.randn(1, 18, 32),
                     target_last_hidden_states=torch.randn(1, 18, 16))
        anchors = torch.tensor([[2, 8]])
        trainer = object.__new__(load_config("config/dmtp7/dmtp7_qwen3_8_27b.py").train.trainer_cls)
        trainer.model = trainer.draft_model = model
        with patch("deepspec.modeling.dmtp.qwen3.modeling.sample_anchor_positions",
                   return_value=(anchors, torch.ones_like(anchors, dtype=torch.bool))), torch.compiler.set_stance("force_eager"):
            ids = batch["input_ids"]
            hidden, _, _ = model._training_blocks(ids, batch["target_hidden_states"], batch["loss_mask"])
            previous = anchors[..., None] + torch.arange(7)
            terms, stats, _ = chunk_loss(model, hidden.reshape(1, 2, 7, 16),
                                         batch["target_last_hidden_states"][0, previous], ids[0, previous],
                                         ids[0, previous + 1], torch.ones_like(previous, dtype=torch.bool))
            factors = terms.new_tensor([args.draft_ce_weight, args.draft_tv_weight,
                                        args.selector_ce_weight, args.selector_tv_weight])
            loss = trainer.run_batch(batch)
            torch.testing.assert_close(loss, terms @ factors / stats[0])
            loss.backward()
            self.assertGreater(model.prev_proj.weight.grad.norm().item(), 0)
            self.assertGreater(model.selector.projection.weight.grad.norm().item(), 0)

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = Qwen3DMTP7Model.from_pretrained(directory, attn_implementation="sdpa")
        self.assertTrue(restored.config.use_selector)
        hidden = torch.randn(1, 7, 16)
        logits = restored.compute_logits(hidden)
        previous = torch.tensor([3])
        tokens, proposal = restored.sample_draft_tokens(logits, first_prev_token_ids=previous,
                                                       hidden_states=hidden)
        for slot in range(7):
            candidates = logits[:, slot].topk(4).indices
            scores = model.selector(logits[:, slot], hidden[:, slot], previous, candidates)
            torch.testing.assert_close(proposal[:, slot].gather(-1, candidates), scores)
            self.assertEqual(proposal[:, slot].isfinite().sum().item(), 4)
            previous = tokens[:, slot]
            torch.testing.assert_close(previous, candidates.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1))

    def test_selector_resume_mode_and_loss_options(self):
        original, _, _ = tiny_model(use_selector=True, selector_rank=4)
        requested, _, _ = tiny_model(use_selector=True, selector_rank=4, top_k=8,
                                     draft_tv_weight=0.4, selector_ce_weight=0.15,
                                     selector_tv_weight=0.25, position_weighting="dpace")
        legacy, _, _ = tiny_model()
        del legacy.config.use_selector
        with self.assertRaisesRegex(ValueError, "use_selector"):
            legacy.apply_resume_config(requested.config)
        with self.assertRaisesRegex(ValueError, "use_selector"):
            original.apply_resume_config(legacy.config)
        original.apply_resume_config(requested.config)
        for key in ("selector_top_k", "draft_tv_weight", "selector_ce_weight", "selector_tv_weight", "position_weighting"):
            self.assertEqual(getattr(original.config, key), getattr(requested.config, key))
        requested.config.selector_rank = 8
        with self.assertRaisesRegex(ValueError, "selector_rank"):
            original.apply_resume_config(requested.config)

    def test_conv_boundaries_and_gradients(self):
        conv = SlotConv(SimpleNamespace(hidden_size=4, conv_kernel_size=3,
                                        block_size=7, conv_group_size=2)).double()
        x = torch.randn(2, 21, 4, dtype=torch.float64, requires_grad=True)
        prepared, coeff = conv.prepare(x)
        torch.testing.assert_close(conv.finish(prepared, coeff), x)
        with torch.no_grad():
            for p in conv.parameters():
                p.normal_(0, 0.2)
        prepared, coeff = conv.prepare(x)
        actual = conv.finish(prepared.tanh(), coeff)
        blocks = x.reshape(2, 3, 7, 4)
        delta = F.linear(blocks, conv.delta_weight).reshape(2, 3, 7, 2, 3, 2)

        def reference(values, side):
            rows = []
            for slot in range(7):
                total = 0
                for offset in range(min(3, slot + 1)):
                    weight = delta[:, :, slot, side, offset].repeat_interleave(2, dim=-1)
                    total = total + values[:, :, slot - offset] * (conv.base_kernel[side, offset] + weight)
                rows.append(total)
            return torch.stack(rows, dim=2)

        expected = reference(reference(blocks, 0).tanh(), 1).reshape_as(x)
        torch.testing.assert_close(actual, expected)
        for a, b in zip(torch.autograd.grad(actual.sum(), (x, *conv.parameters())),
                        torch.autograd.grad(expected.sum(), (x, *conv.parameters()))):
            torch.testing.assert_close(a, b)

    def test_training_loss_and_reload(self):
        model, args, _ = tiny_model()
        ids = torch.randint(0, 47, (2, 18))
        target = torch.randn(2, 18, 32)
        last = torch.randn(2, 18, 16)
        mask = torch.ones_like(ids)
        mask[1] = 0
        mask[0, 9] = 0
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        with torch.compiler.set_stance("force_eager"):
            outputs = model(ids, target, mask, last)
            loss = compute_dmtp7_loss(outputs, args.ce_weights, args.tv_weights, 1)
            loss.backward()
            for layer in model.layers:
                for conv in (layer.attention_conv, layer.mlp_conv):
                    self.assertGreater(conv.delta_weight.grad.abs().sum().item(), 0)
            self.assertIsNone(model.embed_tokens.weight.grad)
            self.assertIsNone(model.lm_head.weight.grad)
            optimizer.step()
            zero = compute_dmtp7_loss(model(ids, target, mask * 0, last), args.ce_weights, args.tv_weights, 1)
            self.assertEqual(zero.item(), 0)
            zero.backward()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            loaded = Qwen3DMTP7Model.from_pretrained(directory, attn_implementation="sdpa")
            self.assertEqual(loaded.config.architectures, ["Qwen3DMTP7Model"])
            for key, value in model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[key], value)

    def test_skip_padding_preserves_sampled_anchors(self):
        model, _, _ = tiny_model()
        model.num_anchors = 192
        length = 140
        ids = torch.arange(length).remainder(47).repeat(2, 1)
        target = torch.randn(2, length, 32)
        mask = torch.zeros_like(ids)
        mask[0, 1:69] = 1
        mask[1, 2:9] = 1
        with torch.compiler.set_stance("force_eager"):
            output, anchors, keep = model._training_blocks(ids, target, mask)
            self.assertEqual(output.shape[1], 128 * model.block_size)
            for row, expected in enumerate((torch.arange(1, 68), torch.arange(2, 8))):
                torch.testing.assert_close(anchors[row, keep[row]], expected)
            _, empty, keep = model._training_blocks(ids, target, mask * 0)
            self.assertEqual(empty.shape[1], 64)
            self.assertFalse(keep.any())

    def test_dynamo_bf16_checkpointed_loss(self):
        model, args, _ = tiny_model(sandwich_norm=True, slot_input_norm=True)
        compiled = torch.compile(model.to(torch.bfloat16), backend="eager", dynamic=True)
        ids = torch.arange(16).reshape(1, -1)
        outputs = compiled(ids, torch.randn(1, 16, 32, dtype=torch.bfloat16),
                           torch.ones_like(ids), torch.randn(1, 16, 16, dtype=torch.bfloat16))
        loss = compute_dmtp7_loss(outputs, args.ce_weights, args.tv_weights, 1.)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_loss_matches_dense_per_slot_reference(self):
        model, args, _ = tiny_model()
        model.loss_chunk_anchors = 64
        hidden = torch.randn(2, 67, 7, 16, requires_grad=True)
        teacher = torch.randn_like(hidden)
        prev = torch.randint(48, hidden.shape[:-1])
        labels = torch.randint(48, prev.shape)
        mask = torch.rand(prev.shape) > 0.5
        mask[:, :, -1] = False
        with patch.object(model, "compute_logits", wraps=model.compute_logits) as project:
            output = model._project_blocks(hidden, teacher, prev, labels, mask, None)
        # Draft and teacher each project one matrix per chunk, including the partial chunk.
        self.assertEqual([call.args[0].shape for call in project.call_args_list],
                         [(2 * 64 * 7, 16)] * 2 + [(2 * 3 * 7, 16)] * 2)
        actual = compute_dmtp7_loss(output, args.ce_weights, args.tv_weights, 1)
        logits = model.lm_head(hidden) + model.markov_head.project_bias(model.markov_head.get_prev_embeddings(prev))
        tv = (logits.softmax(-1) - model.lm_head(teacher).softmax(-1)).abs().sum(-1) / 2
        ce = -logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        confidence = model.predict_confidence_step(hidden, prev)
        bce = F.binary_cross_entropy_with_logits(confidence, 1-tv.detach(), reduction="none")
        expected = hidden.new_zeros(())
        for j in range(7):
            valid = mask[:, :, j]
            if valid.any():
                expected = expected + (ce[:, :, j][valid].mean() * args.ce_weights[j]
                                       + tv[:, :, j][valid].mean() * args.tv_weights[j]
                                       + bce[:, :, j][valid].mean() * args.ce_weights[j] / sum(args.ce_weights))
        torch.testing.assert_close(actual, expected)
        parameters = (hidden, *model.confidence_head.parameters(), *model.markov_head.parameters())
        for a, b in zip(torch.autograd.grad(actual, parameters), torch.autograd.grad(expected, parameters)):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cached_vocab_loss_matches_checkpointed_loss_and_gradients(self):
        model, args, _ = tiny_model(loss_chunk_anchors=2)
        model = model.cuda().bfloat16()
        with torch.no_grad():
            model.markov_head.markov_w2.weight.normal_(0, 0.05)
        hidden = torch.randn(2, 5, 7, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        teacher = torch.randn(2, 12, 16, device="cuda", dtype=torch.bfloat16)
        positions = torch.randint(12, hidden.shape[:-1], device="cuda")
        previous = torch.randint(48, positions.shape, device="cuda")
        labels = torch.randint(48, positions.shape, device="cuda")
        mask = torch.rand(positions.shape, device="cuda") > 0.3
        mask[1] = False
        mask[:, :, -1] = False
        params = (hidden, *model.markov_head.parameters(), *model.confidence_head.parameters())

        def evaluate(cached):
            model.config.cache_vocab_loss = cached
            aligned = model._align_target_hidden(teacher, positions)
            self.assertEqual(torch.is_tensor(aligned), not cached)
            output = model._project_blocks(hidden, aligned, previous, labels, mask, None)
            loss = compute_dmtp7_loss(output, args.ce_weights, args.tv_weights, 1.)
            return output, loss, torch.autograd.grad(loss, params)

        expected, ref_loss, ref_grads = evaluate(False)
        actual, loss, grads = evaluate(True)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
        for grad, reference in zip(grads, ref_grads):
            torch.testing.assert_close(grad.float(), reference.float(), rtol=0.015, atol=1e-5)

    def test_legacy_checkpoint_uses_requested_vocab_cache_setting(self):
        model, _, _ = tiny_model()
        del model.config.cache_vocab_loss
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            Path(directory, "training_state.rank0.pt").touch()
            for enabled in (True, False):
                requested, _, _ = tiny_model(cache_vocab_loss=enabled)
                restored = load_resume_draft_model(resume_checkpoint_dir=directory, draft_model=requested,
                                                   device="cpu", precision_dtype=torch.float32, global_rank=0)
                self.assertEqual(restored.config.cache_vocab_loss, enabled)
                torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_training_blocks_match_incremental_sdpa(self):
        for sandwich in (False, True):
            for slot_norm in (False, True):
                with self.subTest(sandwich_norm=sandwich, slot_input_norm=slot_norm):
                    self.check_training_blocks_match_incremental_sdpa(sandwich, slot_norm)

    @torch.inference_mode()
    def test_layouts_match_reference_and_incremental_cache(self):
        for layout in ("predecessor", "hidden"):
            with self.subTest(layout=layout):
                self.check_training_blocks_match_incremental_sdpa(False, False, layout)

    def test_checkpoint_layout(self):
        with self.assertRaisesRegex(ValueError, "layout"):
            tiny_model(layout="typo")
        original, _, _ = tiny_model()
        del original.config.layout
        for layout in ("hidden", "predecessor"):
            model, _, _ = tiny_model(layout=layout)
            with tempfile.TemporaryDirectory() as directory:
                model.save_pretrained(directory)
                restored = Qwen3DMTP7Model.from_pretrained(directory)
            self.assertEqual(restored.config.layout, layout)
            restored.apply_resume_config(model.config)
            with self.assertRaisesRegex(ValueError, "layout"):
                restored.apply_resume_config(original.config)
        self.assertEqual(Qwen3DMTP7Model(original.config).config.layout, "original")
        del original.config.layout
        original.config.predecessor_slots = True
        self.assertEqual(Qwen3DMTP7Model(original.config).config.layout, "predecessor")

    def check_training_blocks_match_incremental_sdpa(self, sandwich, slot_norm, layout="original"):
        model, _, _ = tiny_model(sandwich_norm=sandwich, slot_input_norm=slot_norm, layout=layout)
        model.eval()
        # Activate the filters so this checks convolution boundaries in both layouts.
        for layer in model.layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                conv.delta_weight.normal_(0, 0.02)
        ids = torch.randint(47, (1, 24))
        teacher = torch.randn(1, 24, 32)
        positions = torch.arange(31).unsqueeze(0)
        # Advance by 8, 3, and 1 tokens, matching full, partial, and zero acceptance.
        anchors = torch.tensor([[1, 9, 12, 13]])
        keep = torch.ones_like(anchors, dtype=torch.bool)
        with patch("deepspec.modeling.dmtp.qwen3.modeling.sample_anchor_positions", return_value=(anchors, keep)), torch.compiler.set_stance("force_eager"):
            full, label_anchors, valid = model._training_blocks(ids, teacher, torch.ones_like(ids))
        with patch.object(model, "_project_blocks") as project:
            model._supervise_blocks(ids, torch.ones_like(ids), None, full, label_anchors, valid)
        previous, labels = project.call_args.args[2:4]
        steps = anchors[..., None] + torch.arange(model.block_size)
        torch.testing.assert_close(previous, ids[0, steps])
        torch.testing.assert_close(labels, ids[0, steps + 1])
        model.set_attn_implementation("sdpa")
        cache = DynamicCache()
        for block, start in enumerate(anchors[0].tolist()):
            cached = cache.get_seq_length()
            # Form just the physically visible context and use explicit slot positions.
            projected = model.fc(teacher[:, :start])
            fused = model.prev_proj(torch.cat((model.prev_norm(projected),
                model.emb_norm(model.embed_tokens(ids[:, 1:start + 1]))), dim=-1))
            end = start - 1 if layout == "predecessor" else start
            context = projected if layout == "hidden" else fused
            reference = model._run_layers(
                target_hidden_states=model.hidden_norm(context[:, :end]),
                noise_embedding=model._slot_inputs(fused[:, -1:]),
                position_ids=positions[:, :end + model.block_size],
            )
            torch.testing.assert_close(full[:, 7*block:7*(block+1)], reference, atol=2e-5, rtol=1e-4)
            actual = model.forward_draft_block(ids, positions, start, teacher[:, cached:start], cache)
            torch.testing.assert_close(actual, full[:, 7*block:7*(block+1)], atol=2e-5, rtol=1e-4)
            self.assertEqual(cache.get_seq_length(), start)

    @torch.inference_mode()
    def test_evaluator_matches_target_greedy(self):
        draft, _, config = tiny_model()
        draft.set_attn_implementation("sdpa")
        target = Qwen3ForCausalLM(config).eval()
        evaluator = object.__new__(Qwen3DMTP7Evaluator)
        evaluator.target_model, evaluator.draft_model = target, draft.eval()
        evaluator.args = SimpleNamespace(max_new_tokens=12, temperature=0., confidence_threshold=0.)
        evaluator.confidence_head_recorder = None
        prefix = torch.tensor([[2, 4, 8]])
        result = evaluator.generate_one_sample(input_ids=prefix, stop_token_ids=None)
        expected = prefix
        for _ in range(12):
            next_id = target(expected).logits[:, -1].argmax(-1, keepdim=True)
            expected = torch.cat((expected, next_id), dim=1)
        torch.testing.assert_close(result.output_ids, expected)

    @torch.inference_mode()
    def test_hybrid_verifier_commits_correct_context_after_rejection(self):
        draft, _, _ = tiny_model()
        draft.set_attn_implementation("sdpa")
        config = Qwen3_5TextConfig(
            vocab_size=48, hidden_size=16, intermediate_size=32, head_dim=8,
            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
            layer_types=["linear_attention", "full_attention", "linear_attention"],
            linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=1, linear_num_value_heads=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                             "partial_rotary_factor": 1., "mrope_section": [1, 1, 2]},
        )
        target = Qwen3_5ForCausalLM(config).eval()
        evaluator = object.__new__(Qwen3DMTP7Evaluator)
        evaluator.target_model, evaluator.draft_model = target, draft.eval()
        evaluator.args = SimpleNamespace(max_new_tokens=16, temperature=0., confidence_threshold=0.)
        evaluator.confidence_head_recorder = None
        prefix = torch.tensor([[3, 6, 9]])
        greedy = prefix
        for _ in range(24):
            greedy = torch.cat((greedy, target(greedy).logits[:, -1].argmax(-1, keepdim=True)), 1)

        expected_accept = iter([7, 2, 0])
        original_propose = evaluator._propose

        def propose(**kwargs):
            start = kwargs["start"]
            ctx = kwargs["context"]
            cached = ctx.past_key_values_draft.get_seq_length()
            full = target(greedy[:, :start], output_hidden_states=True)
            expected_features = torch.cat([full.hidden_states[i+1] for i in draft.target_layer_ids], dim=-1)
            torch.testing.assert_close(ctx.target_hidden_states, expected_features[:, cached:])
            proposal = original_propose(**kwargs)
            accepted = next(expected_accept, 7)
            tokens = greedy[:, start+1:start+8].clone()
            if accepted < 7:
                tokens[:, accepted] = (tokens[:, accepted] + 1) % config.vocab_size
            proposal.verify_input_ids[:, 1:] = tokens
            proposal.draft_probs = F.one_hot(tokens, config.vocab_size).float()
            return proposal

        with patch.object(evaluator, "_propose", side_effect=propose):
            result = evaluator.generate_one_sample(input_ids=prefix, stop_token_ids=None)
        self.assertEqual(result.accepted_draft_lengths[:3], [7, 2, 0])
        torch.testing.assert_close(result.output_ids, greedy[:, :prefix.size(1)+16])
