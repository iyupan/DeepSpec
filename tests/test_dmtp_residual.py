import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3Config

from deepspec.modeling.dflash2.config import build_draft_config
from deepspec.modeling.dflash2.loss import compute_loss, token_ce, total_variation
from deepspec.modeling.dflash2.modeling import Qwen3DFlash2Model
from deepspec.modeling.dmtp_residual.config import build_draft_config as build_dmtp_config
from deepspec.modeling.dmtp_residual.export import export_checkpoint
from deepspec.modeling.dmtp_residual.modeling import QwenDMTPResidualModel
from deepspec.modeling.dspark.common import create_dspark_attention_mask, sample_anchor_positions
from deepspec.trainer.ckpt_manager import load_resume_draft_model
from deepspec.utils.config import load_config, parse_opts_to_config


def tiny_config():
    opts = load_config("config/dmtp/dmtp_qwen3_8_27b_4k.py").model
    opts.update(target_layer_ids=[0], num_draft_layers=1, mask_token_id=30, selector_rank=4,
                top_k=3, conv_group_size=4, num_anchors=1, loss_chunk_anchors=1)
    base = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=24, head_dim=8,
                       num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2)
    return base, opts


def tiny():
    base, opts = tiny_config()
    config = build_draft_config(base, opts)
    config.known_prefix_tokens, config.context_window, config.mtp_prefix_rank = 2, 3, 4
    model = QwenDMTPResidualModel(config)
    model.set_embedding_head_trainable(False)
    return model


class TestDMTPResidual(unittest.TestCase):
    def test_deepspec_recipe_and_shared_parameters_match_dflash2(self):
        ref = load_config("config/dflash2/dflash2_qwen3_8_27b_4k.py")
        cfg = load_config("config/dmtp/dmtp_qwen3_8_27b_4k.py")
        self.assertIsNone(cfg.model.context_window)
        self.assertFalse(cfg.model.shared_context_kv)
        self.assertEqual(cfg.model.layout, "original")
        self.assertFalse(cfg.model.sandwich_norm)
        self.assertFalse(cfg.model.slot_input_norm)
        self.assertEqual(
            {
                k: v
                for k, v in cfg.model.items()
                if k not in ("context_window", "shared_context_kv", "layout", "sandwich_norm", "slot_input_norm")
            },
            ref.model,
        )
        self.assertEqual(cfg.data, ref.data)
        self.assertEqual(cfg.logging, ref.logging)
        self.assertEqual(cfg.seed, ref.seed)
        self.assertEqual({k: v for k, v in cfg.train.items() if k != "trainer_cls"},
                         {k: v for k, v in ref.train.items() if k != "trainer_cls"})
        base, opts = tiny_config()
        torch.manual_seed(42)
        reference = Qwen3DFlash2Model(build_draft_config(base, opts))
        torch.manual_seed(42)
        model = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        self.assertIsNone(model.config.context_window)
        params = dict(model.named_parameters())
        for name, param in reference.named_parameters():
            torch.testing.assert_close(params[name], param, rtol=0, atol=0)
        pos = torch.tensor([[0, 2048, 4095]])
        inputs = torch.zeros(1, 3, 16, dtype=torch.bfloat16)
        actual = model.bfloat16().rotary_emb(inputs, pos)
        expected = reference.bfloat16().rotary_emb(inputs, pos)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        anchors = torch.tensor([[3000]])
        mask = create_dspark_attention_mask(anchor_positions=anchors, block_keep_mask=anchors > 0,
            seq_len=4096, block_size=8, context_window=model.config.context_window, device=anchors.device)
        self.assertTrue(mask.mask_mod(0, 0, 7, 0))
        self.assertFalse(mask.mask_mod(0, 0, 7, 3000))

    def test_silu_conditioner_and_legacy_resume(self):
        base, opts = tiny_config()
        model = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        adapter = model.mtp_prefix_conditioner
        hidden = torch.randn(2, model.config.hidden_size, requires_grad=True)
        delta = adapter(hidden)
        torch.testing.assert_close(delta, torch.zeros_like(delta))
        delta.sum().backward()
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(hidden.grad)
        with torch.no_grad():
            adapter.up.weight.normal_()
        x = hidden.detach() * (hidden.detach().square().mean(-1, keepdim=True) + adapter.eps).rsqrt()
        expected = adapter.up(torch.nn.functional.silu(adapter.down(x)))
        torch.testing.assert_close(adapter(hidden), expected)
        self.assertFalse(torch.allclose(adapter(hidden), adapter.up(adapter.down(x))))
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            resumed = build_dmtp_config(base, opts, resume_dir=temp)
            self.assertEqual(resumed.mtp_prefix_activation, "silu")
            restored = QwenDMTPResidualModel.from_pretrained(temp)
            torch.testing.assert_close(restored.mtp_prefix_conditioner(hidden), expected)
            del model.config.mtp_prefix_activation
            model.config.save_pretrained(temp)
            resumed = build_dmtp_config(base, opts, resume_dir=temp)
            self.assertEqual(resumed.mtp_prefix_activation, "none")
            restored = QwenDMTPResidualModel.from_pretrained(temp)
            torch.testing.assert_close(restored.mtp_prefix_conditioner(hidden), adapter.up(adapter.down(x)))

    def test_checkpoint_recipe_compatibility(self):
        base, opts = tiny_config()
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp)/"train", Path(temp)/"serve"
            tiny().save_pretrained(source)
            with self.assertRaisesRegex(ValueError, "different DMTP draft architectures"):
                build_dmtp_config(base, opts, resume_dir=source)
            cfg = build_dmtp_config(base, opts)
            QwenDMTPResidualModel(cfg).save_pretrained(source)
            self.assertIsNone(build_dmtp_config(base, opts, resume_dir=source).context_window)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                export_checkpoint(source, output)
            self.assertFalse(output.exists())

    def test_long_positions_retain_fp32_rotary_frequencies(self):
        model = tiny()
        pos = torch.tensor([[0, 2048, 4095]])
        hidden = torch.zeros(1, 3, 16)
        reference = model.rotary_emb(hidden, pos)
        actual = model.bfloat16().rotary_emb(hidden.bfloat16(), pos)
        for got, want in zip(actual, reference):
            self.assertEqual(got.dtype, torch.float32)
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_window_and_isolation(self):
        anchors = torch.tensor([[4, 6]])
        mask = create_dspark_attention_mask(anchor_positions=anchors, block_keep_mask=anchors > 0,
            seq_len=9, block_size=8, context_window=3, device=anchors.device)
        for q in range(16):
            visible = [k for k in range(25) if mask.mask_mod(0, 0, q, k)]
            start = q // 8
            a = anchors[0, start].item()
            self.assertEqual(visible, list(range(a-3, a)) + list(range(9+8*start, 17+8*start)))

    def test_anchor_requires_a_supervised_t2(self):
        base, opts = tiny_config()
        opts.num_anchors = 8
        model = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        # Row 0 has a supervised triple at 3 and a pair at the end.
        # Row 1 starts with a triple at 0 (no MTP history) and ends with a pair.
        mask = torch.tensor([[1, 1, 0, 1, 1, 1, 0, 1, 1],
                             [1, 1, 1, 0, 0, 0, 0, 1, 1]])
        ids = torch.arange(9).expand(2, -1)
        hidden = torch.randn(2, 9, 16)
        with patch.object(model, "_slot_inputs", wraps=model._slot_inputs) as slots, \
                patch.object(model, "_project_blocks") as project, \
                patch("deepspec.modeling.dspark.common.add_metric") as log, \
                torch.compiler.set_stance("force_eager"):
            model(ids, hidden, mask, hidden, hidden)
        _, anchors, keep, _ = slots.call_args.args
        self.assertEqual(anchors[keep].tolist(), [3])
        self.assertEqual(keep.sum(1).tolist(), [1, 0])
        labels, valid = project.call_args.args[3:5]
        self.assertEqual(labels[valid].tolist(), [5])
        torch.testing.assert_close(valid[..., 0], keep)
        counts = {args[0]: args[1].item() for args, _ in log.call_args_list}
        self.assertEqual(counts["valid_anchors_abs"], 1)
        self.assertEqual(counts["sampled_anchors_abs"], 1)
        for length in (1, 2):
            _, short_keep = sample_anchor_positions(seq_len=length, loss_mask=mask[:, :length],
                num_anchors=8, device=ids.device, candidate_mask_fn=model.anchor_candidate_mask)
            self.assertFalse(short_keep.any())

    def test_suffix_alignment_and_gradients(self):
        torch.manual_seed(17)
        model = QwenDMTPResidualModel(build_dmtp_config(*tiny_config()))
        model.set_embedding_head_trainable(False)
        ids = torch.arange(10)[None]
        anchor, keep = torch.tensor([[2]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        mask[:, 7] = 0
        mtp = torch.randn(1, 10, 16)
        teacher = torch.randn_like(mtp)
        base_slots = model._slot_inputs(ids, anchor, keep, mtp[:, 2:3])
        torch.testing.assert_close(base_slots, model.embed_tokens(torch.tensor([[2, 3] + [30]*6])))
        with torch.no_grad():
            model.mtp_prefix_conditioner.up.weight.fill_(0.2)
        actual = model._slot_inputs(ids, anchor, keep, mtp[:, 2:3])
        torch.testing.assert_close(base_slots[:, [0,2,3,4,5,6,7]], actual[:, [0,2,3,4,5,6,7]])
        self.assertFalse(torch.equal(actual[:, 1], base_slots[:, 1]))
        with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions", return_value=(anchor, keep)), \
                patch.object(model, "_project_blocks", wraps=model._project_blocks) as project, \
                torch.compiler.set_stance("force_eager"):
            loss = compute_loss(model(ids, teacher, mask, teacher, mtp), model.config)
            loss.backward()
        _, reference, previous, labels, valid, _ = project.call_args.args
        torch.testing.assert_close(reference, teacher[:, None, 3:9])
        self.assertEqual(previous.tolist(), [[[3,4,5,6,7,8]]])
        self.assertEqual(labels.tolist(), [[[4,5,6,7,8,9]]])
        self.assertEqual(valid.tolist(), [[[True,True,True,False,False,False]]])
        for param in (model.mtp_prefix_conditioner.up.weight, model.selector.projection.weight,
                      model.layers[0].self_attn.q_proj.weight):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertIsNone(model.lm_head.weight.grad)
        self.assertIsNone(model.embed_tokens.weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.no_grad()
    def test_native_metrics_match_dense_with_masked_anchors(self):
        model = tiny().cuda().bfloat16()
        hidden = torch.randn(2, 7, 16, device="cuda", dtype=torch.bfloat16)
        teacher = torch.randn_like(hidden)
        labels = torch.randint(32, (2, 7), device="cuda")
        keep = labels % 3 == 0
        keep[1] = False
        for valid, reference in ((keep, teacher), (keep, hidden), (torch.zeros_like(keep), teacher)):
            with patch("deepspec.modeling.dmtp_residual.modeling.add_metric") as log:
                model._record_native_step(hidden, reference, labels, valid)
            draft_logits = model.compute_logits(hidden)
            ce = (token_ce(draft_logits, labels) * valid).sum()
            tv = (total_variation(draft_logits, model.compute_logits(reference)) * valid).sum()
            expected = {"ce@1": ce, "tv_loss@0": tv, "accept_rate@0": valid.sum() - tv}
            self.assertEqual(len(log.call_args_list), len(expected))
            for (name, value), kwargs in log.call_args_list:
                torch.testing.assert_close(value, expected[name], rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(kwargs["den"], valid.sum())

    def test_export_separates_shared_tables(self):
        model = tiny()
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp)/"train", Path(temp)/"serve"
            model.save_pretrained(source, max_shard_size="6KB")
            export_checkpoint(source, output)
            with safe_open(output/"model.safetensors", framework="pt") as weights:
                self.assertNotIn("embed_tokens.weight", weights.keys())
                self.assertNotIn("lm_head.weight", weights.keys())
                torch.testing.assert_close(weights.get_tensor("candidate_selector.predecessor_codebook"),
                                           model.selector.predecessor.weight)
                torch.testing.assert_close(weights.get_tensor("layers.0.attention_conv.kernel_projection.weight"),
                                           model.layers[0].attention_conv.delta_weight)
            with self.assertRaises(FileExistsError):
                export_checkpoint(source, output)

    def test_shared_slot_input_norm(self):
        for recipe in ("config/dmtp/dmtp_qwen3_8_27b_4k.py", "config/dmtp/dmtp_qwen3_8_27b_incoai_4k.py"):
            default = parse_opts_to_config([], load_config(recipe))
            enabled = parse_opts_to_config(["model.slot_input_norm=true"], load_config(recipe))
            self.assertFalse(default.model.slot_input_norm)
            self.assertTrue(enabled.model.slot_input_norm)
            self.assertEqual(enabled.exp_name, default.exp_name + "_slot_input_norm")
            self.assertNotEqual(enabled.logging.checkpoint_dir, default.logging.checkpoint_dir)
            custom = parse_opts_to_config(["model.slot_input_norm=1", "exp_name=custom"], load_config(recipe))
            self.assertEqual(custom.exp_name, "custom")

        base, opts = tiny_config()
        invalid = opts.copy()
        invalid.slot_input_norm = "invalid"
        with self.assertRaises(ValueError):
            build_dmtp_config(base, invalid)

        torch.manual_seed(23)
        opts_on = opts.copy()
        opts_on.slot_input_norm = True
        model = QwenDMTPResidualModel(build_dmtp_config(base, opts_on))
        model.set_embedding_head_trainable(False)
        torch.testing.assert_close(model.slot_input_norm.weight, torch.full((base.hidden_size,), 0.002))

        ids = torch.arange(10)[None]
        anchor, keep = torch.tensor([[2]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        mtp = torch.randn(1, 10, base.hidden_size)
        teacher = torch.randn_like(mtp)
        with torch.no_grad():
            model.mtp_prefix_conditioner.up.weight.fill_(0.5)
        a = model.embed_tokens(ids[:, 2:3])
        t1 = model.embed_tokens(ids[:, 3:4]) + model.mtp_prefix_conditioner(mtp[:, 2:3])
        masks = model.embed_tokens.weight[model.mask_token_id].expand(1, 1, 6, base.hidden_size)
        raw = torch.cat((a.unsqueeze(-2), t1.unsqueeze(-2), masks), dim=-2).flatten(1, 2)
        actual = model._slot_inputs(ids, anchor, keep, mtp[:, 2:3])
        expected = F.rms_norm(raw, (base.hidden_size,), eps=model.config.rms_norm_eps) * 0.002
        torch.testing.assert_close(actual, expected)
        slot_rms = actual.square().mean(-1).sqrt()
        torch.testing.assert_close(slot_rms, torch.full_like(slot_rms, 0.002), rtol=1e-4, atol=1e-5)

        with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions", return_value=(anchor, keep)), \
                torch.compiler.set_stance("force_eager"):
            loss = compute_loss(model(ids, teacher, mask, teacher, mtp), model.config)
            loss.backward()
        self.assertGreater(model.slot_input_norm.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.mtp_prefix_conditioner.up.weight.grad.abs().sum().item(), 0)

        with tempfile.TemporaryDirectory() as temp:
            with torch.no_grad():
                model.slot_input_norm.weight.fill_(0.007)
            model.save_pretrained(temp)
            self.assertTrue(build_dmtp_config(base, opts_on, resume_dir=temp).slot_input_norm)
            loaded = QwenDMTPResidualModel.from_pretrained(temp)
            torch.testing.assert_close(loaded._slot_inputs(ids, anchor, keep, mtp[:, 2:3]),
                                       model._slot_inputs(ids, anchor, keep, mtp[:, 2:3]))
            with self.assertRaisesRegex(ValueError, "slot_input_norm"):
                build_dmtp_config(base, opts, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            disabled = QwenDMTPResidualModel(build_dmtp_config(base, opts))
            with self.assertRaisesRegex(ValueError, "slot_input_norm"):
                load_resume_draft_model(resume_checkpoint_dir=temp, draft_model=disabled,
                                        device="cpu", precision_dtype=torch.float32, global_rank=0)

        # Legacy checkpoints lacking slot_input_norm stay compatible when disabled.
        disabled = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        del disabled.config.slot_input_norm
        legacy = QwenDMTPResidualModel(disabled.config)
        legacy.load_state_dict(disabled.state_dict(), strict=True)
        torch.testing.assert_close(legacy._slot_inputs(ids, anchor, keep, mtp[:, 2:3]),
                                   disabled._slot_inputs(ids, anchor, keep, mtp[:, 2:3]))

        # SGLang export rejects checkpoints with slot_input_norm enabled.
        incoai = tiny()
        incoai.config.slot_input_norm = True
        incoai = QwenDMTPResidualModel(incoai.config)
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "train", Path(temp) / "serve"
            incoai.save_pretrained(source)
            with self.assertRaisesRegex(ValueError, "slot_input_norm"):
                export_checkpoint(source, output)
            self.assertFalse(output.exists())

    def test_hidden_layout_seven_slots_and_shared_projection(self):
        recipe = "config/dmtp/dmtp_qwen3_8_27b_4k.py"
        default = parse_opts_to_config([], load_config(recipe))
        hidden_cfg = parse_opts_to_config(["model.layout=hidden"], load_config(recipe))
        self.assertEqual((default.model.layout, default.model.block_size), ("original", 8))
        self.assertEqual((hidden_cfg.model.layout, hidden_cfg.model.block_size), ("hidden", 7))
        self.assertEqual(hidden_cfg.exp_name, default.exp_name + "_hidden")
        both = parse_opts_to_config(["model.layout=hidden", "model.slot_input_norm=1"], load_config(recipe))
        self.assertEqual(both.model.block_size, 7)
        self.assertEqual(both.exp_name, default.exp_name + "_slot_input_norm_hidden")

        base, opts = tiny_config()
        invalid = opts.copy()
        invalid.layout = "predecessor"
        with self.assertRaises(ValueError):
            build_dmtp_config(base, invalid)
        warm = opts.copy()
        warm.update(layout="hidden", block_size=7, draft_init_path="/unused")
        with self.assertRaisesRegex(ValueError, "hidden layout"):
            build_dmtp_config(base, warm)

        torch.manual_seed(31)
        opts_hidden = opts.copy()
        opts_hidden.update(layout="hidden", block_size=7, slot_input_norm=True)
        model = QwenDMTPResidualModel(build_dmtp_config(base, opts_hidden))
        model.set_embedding_head_trainable(False)
        self.assertEqual(model.first_prediction_slot, 1)
        self.assertIsNone(model.mtp_prefix_conditioner)
        self.assertEqual(tuple(model.prev_proj.weight.shape), (base.hidden_size, 2 * base.hidden_size))

        ids = torch.arange(10)[None]
        anchor, keep = torch.tensor([[2]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        mask[:, 7] = 0
        mtp = torch.randn(1, 10, base.hidden_size, requires_grad=True)
        teacher = torch.randn(1, 10, base.hidden_size)
        projected = model.fc(teacher)
        actual = model._slot_inputs(ids, anchor, keep, mtp[:, 2:3], prev_projected=projected[:, 1:2])
        self.assertEqual(tuple(actual.shape), (1, 7, base.hidden_size))
        s0 = model.prev_proj(torch.cat((model.prev_norm(projected[:, 1:2]),
                                        model.emb_norm(model.embed_tokens(ids[:, 2:3]))), dim=-1))
        s1 = model.prev_proj(torch.cat((model.prev_norm(mtp[:, 2:3].detach()),
                                        model.emb_norm(model.embed_tokens(ids[:, 3:4]))), dim=-1))
        masks = model.embed_tokens.weight[model.mask_token_id].expand(1, 1, 5, base.hidden_size)
        raw = torch.cat((s0.unsqueeze(-2), s1.unsqueeze(-2), masks), dim=-2).flatten(1, 2)
        expected = F.rms_norm(raw, (base.hidden_size,), eps=model.config.rms_norm_eps) * 0.002
        torch.testing.assert_close(actual, expected)
        slot_rms = actual.square().mean(-1).sqrt()
        torch.testing.assert_close(slot_rms, torch.full_like(slot_rms, 0.002), rtol=1e-4, atol=1e-5)

        logged = []
        with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions", return_value=(anchor, keep)), \
                patch.object(model, "_project_blocks", wraps=model._project_blocks) as project, \
                patch("deepspec.modeling.dmtp_residual.modeling.add_metric", side_effect=lambda k, *a, **kw: logged.append(k)), \
                patch("deepspec.modeling.dflash2.loss.add_metric", side_effect=lambda k, *a, **kw: logged.append(k)), \
                torch.compiler.set_stance("force_eager"):
            loss = compute_loss(model(ids, teacher, mask, teacher, mtp), model.config)
            loss.backward()
        out_4d, reference, previous, labels, valid, _ = project.call_args.args
        self.assertEqual(tuple(out_4d.shape), (1, 1, 6, base.hidden_size))
        torch.testing.assert_close(reference, teacher[:, None, 3:9])
        self.assertEqual(previous.tolist(), [[[3, 4, 5, 6, 7, 8]]])
        self.assertEqual(labels.tolist(), [[[4, 5, 6, 7, 8, 9]]])
        self.assertEqual(valid.tolist(), [[[True, True, True, False, False, False]]])
        for slot in range(1, 8):
            self.assertIn(f"ce@{slot}", logged)
        for slot in range(7):
            self.assertIn(f"tv_loss@{slot}", logged)
            self.assertIn(f"accept_rate@{slot}", logged)
        for param in (model.prev_proj.weight, model.prev_norm.weight, model.emb_norm.weight,
                      model.fc.weight, model.slot_input_norm.weight, model.selector.projection.weight,
                      model.layers[0].self_attn.q_proj.weight):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertIsNone(mtp.grad)
        self.assertIsNone(model.embed_tokens.weight.grad)
        self.assertIsNone(model.lm_head.weight.grad)

        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            self.assertEqual(build_dmtp_config(base, opts_hidden, resume_dir=temp).layout, "hidden")
            loaded = QwenDMTPResidualModel.from_pretrained(temp)
            torch.testing.assert_close(
                loaded._slot_inputs(ids, anchor, keep, mtp[:, 2:3], prev_projected=loaded.fc(teacher)[:, 1:2]),
                model._slot_inputs(ids, anchor, keep, mtp[:, 2:3], prev_projected=model.fc(teacher)[:, 1:2]),
            )
            with self.assertRaisesRegex(ValueError, "layout"):
                build_dmtp_config(base, opts, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            opts_orig_norm = opts.copy()
            opts_orig_norm.slot_input_norm = True
            original = QwenDMTPResidualModel(build_dmtp_config(base, opts_orig_norm))
            with self.assertRaisesRegex(ValueError, "layout"):
                load_resume_draft_model(resume_checkpoint_dir=temp, draft_model=original,
                                        device="cpu", precision_dtype=torch.float32, global_rank=0)
            with self.assertRaisesRegex(ValueError, "layout"):
                export_checkpoint(Path(temp), Path(temp) / "serve")

        # Legacy checkpoints without layout load cleanly as original.
        original = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        del original.config.layout
        legacy = QwenDMTPResidualModel(original.config)
        self.assertEqual(legacy.config.layout, "original")
        self.assertEqual(legacy.first_prediction_slot, 2)
        legacy.load_state_dict(original.state_dict(), strict=True)

    def test_sandwich_norm(self):
        for recipe in ("config/dmtp/dmtp_qwen3_8_27b_4k.py", "config/dmtp/dmtp_qwen3_8_27b_incoai_4k.py"):
            default = parse_opts_to_config([], load_config(recipe))
            on = parse_opts_to_config(["model.sandwich_norm=1"], load_config(recipe))
            self.assertFalse(default.model.sandwich_norm)
            self.assertTrue(on.model.sandwich_norm)
            self.assertEqual(on.exp_name, default.exp_name + "_sandwich")
            all_on = parse_opts_to_config(
                ["model.sandwich_norm=true", "model.slot_input_norm=1", "model.layout=hidden"],
                load_config(recipe),
            )
            self.assertEqual(all_on.exp_name, default.exp_name + "_sandwich_slot_input_norm_hidden")
            self.assertEqual(all_on.model.block_size, 7)

        base, opts = tiny_config()
        invalid = opts.copy()
        invalid.sandwich_norm = "invalid"
        with self.assertRaises(ValueError):
            build_dmtp_config(base, invalid)

        ids = torch.arange(10)[None]
        anchor, keep = torch.tensor([[2]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        mtp = torch.randn(1, 10, base.hidden_size)
        teacher = torch.randn_like(mtp)
        for layout, block_size in (("original", 8), ("hidden", 7)):
            with self.subTest(layout=layout):
                torch.manual_seed(41)
                cur = opts.copy()
                cur.update(layout=layout, block_size=block_size, sandwich_norm=True, slot_input_norm=True)
                model = QwenDMTPResidualModel(build_dmtp_config(base, cur))
                model.set_embedding_head_trainable(False)
                layer = model.layers[0]
                torch.testing.assert_close(layer.attention_output_norm.weight, torch.full((base.hidden_size,), 0.04364))
                torch.testing.assert_close(layer.mlp_output_norm.weight, torch.full((base.hidden_size,), 0.03086))
                with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions",
                           return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                    loss = compute_loss(model(ids, teacher, mask, teacher, mtp), model.config)
                    loss.backward()
                self.assertGreater(layer.attention_output_norm.weight.grad.abs().sum().item(), 0)
                self.assertGreater(layer.mlp_output_norm.weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.slot_input_norm.weight.grad.abs().sum().item(), 0)

        with tempfile.TemporaryDirectory() as temp:
            cur = opts.copy()
            cur.sandwich_norm = True
            model = QwenDMTPResidualModel(build_dmtp_config(base, cur))
            with torch.no_grad():
                model.layers[0].attention_output_norm.weight.fill_(0.09)
                model.layers[0].mlp_output_norm.weight.fill_(0.07)
            model.save_pretrained(temp)
            self.assertTrue(build_dmtp_config(base, cur, resume_dir=temp).sandwich_norm)
            loaded = QwenDMTPResidualModel.from_pretrained(temp)
            torch.testing.assert_close(loaded.layers[0].attention_output_norm.weight,
                                       model.layers[0].attention_output_norm.weight)
            torch.testing.assert_close(loaded.layers[0].mlp_output_norm.weight,
                                       model.layers[0].mlp_output_norm.weight)
            with self.assertRaisesRegex(ValueError, "sandwich_norm"):
                build_dmtp_config(base, opts, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            disabled = QwenDMTPResidualModel(build_dmtp_config(base, opts))
            with self.assertRaisesRegex(ValueError, "sandwich_norm"):
                load_resume_draft_model(resume_checkpoint_dir=temp, draft_model=disabled,
                                        device="cpu", precision_dtype=torch.float32, global_rank=0)

        # Legacy checkpoints lacking sandwich_norm stay compatible when disabled.
        disabled = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        del disabled.config.sandwich_norm
        legacy = QwenDMTPResidualModel(disabled.config)
        legacy.load_state_dict(disabled.state_dict(), strict=True)

        # SGLang export rejects checkpoints with sandwich_norm enabled.
        incoai = tiny()
        incoai.config.sandwich_norm = True
        incoai = QwenDMTPResidualModel(incoai.config)
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "train", Path(temp) / "serve"
            incoai.save_pretrained(source)
            with self.assertRaisesRegex(ValueError, "sandwich_norm"):
                export_checkpoint(source, output)
            self.assertFalse(output.exists())

    def test_configurable_swa_context_window(self):
        recipe = "config/dmtp/dmtp_qwen3_8_27b_4k.py"
        default = parse_opts_to_config([], load_config(recipe))
        swa = parse_opts_to_config(["model.context_window=1024"], load_config(recipe))
        self.assertIsNone(default.model.context_window)
        self.assertEqual(swa.model.context_window, 1024)
        self.assertEqual(swa.exp_name, default.exp_name + "_swa1024")
        combo = parse_opts_to_config(
            ["model.sandwich_norm=1", "model.slot_input_norm=1", "model.layout=hidden", "model.context_window=512"],
            load_config(recipe),
        )
        self.assertEqual(combo.exp_name, default.exp_name + "_sandwich_slot_input_norm_hidden_swa512")
        self.assertEqual(combo.model.block_size, 7)

        base, opts = tiny_config()
        for bad in (0, -4, True, "512", 7):
            cur = opts.copy()
            cur.context_window = bad
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_dmtp_config(base, cur)
        warm = opts.copy()
        warm.update(draft_init_path="/unused", context_window=512)
        with self.assertRaisesRegex(ValueError, "2048"):
            build_dmtp_config(base, warm)

        # Verify query-relative SWA matches vLLM/FlashAttention (q_pos - kv_pos < W)
        # and ignores context strictly before anchor - W + 1 for both layouts.
        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        mtp = torch.randn(1, 20, base.hidden_size)
        for layout, block_size, window in (("original", 8, 9), ("hidden", 7, 8)):
            with self.subTest(layout=layout):
                torch.manual_seed(53)
                cur = opts.copy()
                cur.update(layout=layout, block_size=block_size, context_window=window)
                dcfg = build_dmtp_config(base, cur)
                self.assertFalse(dcfg.is_causal)
                self.assertTrue(dcfg.use_sliding_window)
                self.assertEqual(dcfg.sliding_window, window)
                self.assertEqual(dcfg.layer_types, ["sliding_attention"] * dcfg.num_hidden_layers)
                self.assertEqual(dcfg.max_window_layers, dcfg.num_hidden_layers)
                model = QwenDMTPResidualModel(dcfg)
                model.set_embedding_head_trainable(False)
                self.assertEqual(model.config.context_window, window)
                self.assertTrue(model.layers[0].self_attn.use_fp32_rotary)

                # Verify exact query-relative per-slot mask bounds.
                attn_mask = create_dspark_attention_mask(
                    anchor_positions=anchor, block_keep_mask=keep, seq_len=20,
                    block_size=block_size, context_window=window, window_mode="query",
                    device=ids.device,
                )
                for s in range(block_size):
                    visible = [k for k in range(20 + block_size) if attn_mask.mask_mod(0, 0, s, k)]
                    expected_ctx = list(range(12 + s - window + 1, 12))
                    expected_blk = list(range(20, 20 + block_size))
                    self.assertEqual(visible, expected_ctx + expected_blk)

                # Slot 0 has the widest left reach: [12 - window + 1, 12).
                # Positions < 12 - window + 1 are completely invisible to every slot.
                cutoff = 12 - window + 1
                teacher = torch.randn(1, 20, base.hidden_size, requires_grad=True)
                perturbed = teacher.detach().clone()
                perturbed[:, :cutoff] += 100.0
                with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions",
                           return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                    loss = compute_loss(model(ids, teacher, mask, teacher.detach(), mtp), model.config)
                    loss.backward()
                    loss_perturbed = compute_loss(
                        model(ids, perturbed, mask, teacher.detach(), mtp), model.config
                    )
                torch.testing.assert_close(loss.detach(), loss_perturbed.detach(), rtol=0, atol=0)
                torch.testing.assert_close(teacher.grad[:, :cutoff], torch.zeros_like(teacher.grad[:, :cutoff]))
                self.assertGreater(teacher.grad[:, cutoff:12].abs().sum().item(), 0)

        # Save, reload, and resume mismatch validation.
        cur = opts.copy()
        cur.update(layout="hidden", block_size=7, context_window=8)
        model = QwenDMTPResidualModel(build_dmtp_config(base, cur))
        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            self.assertEqual(build_dmtp_config(base, cur, resume_dir=temp).context_window, 8)
            loaded = QwenDMTPResidualModel.from_pretrained(temp)
            self.assertEqual(loaded.config.context_window, 8)
            self.assertEqual(loaded.config.sliding_window, 8)
            self.assertFalse(loaded.config.is_causal)
            self.assertEqual(loaded.config.layer_types, ["sliding_attention"])
            other = cur.copy()
            other.context_window = 16
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_dmtp_config(base, other, resume_dir=temp)
            no_swa = cur.copy()
            no_swa.context_window = None
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_dmtp_config(base, no_swa, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            with self.assertRaisesRegex(ValueError, "context_window"):
                load_resume_draft_model(
                    resume_checkpoint_dir=temp,
                    draft_model=QwenDMTPResidualModel(build_dmtp_config(base, other)),
                    device="cpu", precision_dtype=torch.float32, global_rank=0,
                )

    def test_shared_context_kv(self):
        recipe = "config/dmtp/dmtp_qwen3_8_27b_4k.py"
        default = parse_opts_to_config([], load_config(recipe))
        shared_cfg = parse_opts_to_config(["model.shared_context_kv=1"], load_config(recipe))
        self.assertFalse(default.model.shared_context_kv)
        self.assertTrue(shared_cfg.model.shared_context_kv)
        self.assertEqual(shared_cfg.exp_name, default.exp_name + "_shared_kv")
        combo = parse_opts_to_config(
            [
                "model.sandwich_norm=1", "model.slot_input_norm=1",
                "model.layout=hidden", "model.context_window=128", "model.shared_context_kv=true",
            ],
            load_config(recipe),
        )
        self.assertEqual(combo.exp_name, default.exp_name + "_sandwich_slot_input_norm_hidden_swa128_shared_kv")

        base, opts = tiny_config()
        invalid = opts.copy()
        invalid.shared_context_kv = "invalid"
        with self.assertRaises(ValueError):
            build_dmtp_config(base, invalid)
        warm = opts.copy()
        warm.update(draft_init_path="/unused", shared_context_kv=True)
        with self.assertRaisesRegex(ValueError, "shared_context_kv"):
            build_dmtp_config(base, warm)

        # For a 1-layer model, shared_context_kv must match independent context KV identically.
        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher = torch.randn(1, 20, base.hidden_size)
        mtp = torch.randn_like(teacher)
        for layout, block_size, window in (("original", 8, None), ("hidden", 7, 8)):
            with self.subTest(one_layer_layout=layout, window=window):
                cur_off = opts.copy()
                cur_off.update(layout=layout, block_size=block_size, context_window=window,
                               slot_input_norm=True, sandwich_norm=True, shared_context_kv=False)
                cur_on = cur_off.copy()
                cur_on.shared_context_kv = True
                torch.manual_seed(67)
                m_off = QwenDMTPResidualModel(build_dmtp_config(base, cur_off))
                m_off.set_embedding_head_trainable(False)
                torch.manual_seed(67)
                m_on = QwenDMTPResidualModel(build_dmtp_config(base, cur_on))
                m_on.set_embedding_head_trainable(False)
                with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions",
                           return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                    loss_off = compute_loss(m_off(ids, teacher, mask, teacher, mtp), m_off.config)
                    loss_off.backward()
                    loss_on = compute_loss(m_on(ids, teacher, mask, teacher, mtp), m_on.config)
                    loss_on.backward()
                torch.testing.assert_close(loss_on, loss_off, rtol=1e-5, atol=1e-5)
                for (name, p_off), (_, p_on) in zip(m_off.named_parameters(), m_on.named_parameters()):
                    if p_off.grad is not None:
                        torch.testing.assert_close(p_on.grad, p_off.grad, rtol=1e-5, atol=1e-5, msg=name)

        # Multi-layer test: Layer 1 reuses Layer 0's context K/V (never projects context length 20),
        # while still training its own k_proj/v_proj/k_norm on the 7 draft slots.
        cur2 = opts.copy()
        cur2.update(num_draft_layers=2, layout="hidden", block_size=7, context_window=8,
                    slot_input_norm=True, sandwich_norm=True, shared_context_kv=True)
        torch.manual_seed(71)
        m2 = QwenDMTPResidualModel(build_dmtp_config(base, cur2))
        m2.set_embedding_head_trainable(False)
        k1_shapes, v1_shapes = [], []
        h_k1 = m2.layers[1].self_attn.k_proj.register_forward_pre_hook(
            lambda _mod, args: k1_shapes.append(tuple(args[0].shape))
        )
        h_v1 = m2.layers[1].self_attn.v_proj.register_forward_pre_hook(
            lambda _mod, args: v1_shapes.append(tuple(args[0].shape))
        )
        try:
            with patch("deepspec.modeling.dmtp_residual.modeling.sample_anchor_positions",
                       return_value=(anchor, keep)), \
                    torch.compiler.set_stance("force_eager"):
                loss = compute_loss(m2(ids, teacher, mask, teacher, mtp), m2.config)
                loss.backward()
        finally:
            h_k1.remove()
            h_v1.remove()
        self.assertEqual(k1_shapes, [(1, 7, base.hidden_size)])
        self.assertEqual(v1_shapes, [(1, 7, base.hidden_size)])
        for idx in (0, 1):
            attn = m2.layers[idx].self_attn
            for p in (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.k_norm.weight):
                self.assertGreater(p.grad.abs().sum().item(), 0)

        with tempfile.TemporaryDirectory() as temp:
            m2.save_pretrained(temp)
            self.assertTrue(build_dmtp_config(base, cur2, resume_dir=temp).shared_context_kv)
            loaded = QwenDMTPResidualModel.from_pretrained(temp)
            self.assertTrue(loaded.config.shared_context_kv)
            cur2_off = cur2.copy()
            cur2_off.shared_context_kv = False
            with self.assertRaisesRegex(ValueError, "shared_context_kv"):
                build_dmtp_config(base, cur2_off, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            with self.assertRaisesRegex(ValueError, "shared_context_kv"):
                load_resume_draft_model(
                    resume_checkpoint_dir=temp,
                    draft_model=QwenDMTPResidualModel(build_dmtp_config(base, cur2_off)),
                    device="cpu", precision_dtype=torch.float32, global_rank=0,
                )

        # Legacy checkpoints lacking shared_context_kv stay compatible when disabled.
        disabled = QwenDMTPResidualModel(build_dmtp_config(base, opts))
        del disabled.config.shared_context_kv
        legacy = QwenDMTPResidualModel(disabled.config)
        legacy.load_state_dict(disabled.state_dict(), strict=True)

        # SGLang export rejects shared_context_kv checkpoints.
        incoai = tiny()
        incoai.config.shared_context_kv = True
        incoai = QwenDMTPResidualModel(incoai.config)
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "train", Path(temp) / "serve"
            incoai.save_pretrained(source)
            with self.assertRaisesRegex(ValueError, "shared_context_kv"):
                export_checkpoint(source, output)
            self.assertFalse(output.exists())
