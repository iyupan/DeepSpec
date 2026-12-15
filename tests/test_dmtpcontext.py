import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.modeling.dmtp_residual.config import build_draft_config as build_dmtp_config
from deepspec.modeling.dmtp_residual.modeling import QwenDMTPResidualModel
from deepspec.modeling.dmtpcontext.config import build_draft_config
from deepspec.modeling.dmtpcontext.modeling import QwenDMTPContextModel
from deepspec.modeling.dmtpswa.config import build_draft_config as build_dmtpswa_config
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.trainer.ckpt_manager import load_resume_draft_model
from deepspec.utils.config import load_config, parse_opts_to_config


def tiny_config(**overrides):
    opts = load_config("config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py").model
    opts.update(
        num_draft_layers=2,
        mask_token_id=30,
        selector_rank=4,
        top_k=3,
        conv_group_size=4,
        num_anchors=1,
        loss_chunk_anchors=1,
        context_window=8,
    )
    opts.update(overrides)
    base = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        head_dim=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
    )
    return base, opts


class TestDMTPContext(unittest.TestCase):
    def test_base_config_and_slot0_matches_dmtpswa_slot1(self):
        recipe = "config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py"
        cfg = parse_opts_to_config([], load_config(recipe))
        self.assertEqual(cfg.model.block_size, 6)
        self.assertEqual(cfg.model.context_window, 2048)
        self.assertNotIn("target_layer_ids", cfg.model)

        swa128 = parse_opts_to_config(["model.context_window=128"], load_config(recipe))
        self.assertEqual(swa128.model.context_window, 128)
        self.assertEqual(swa128.exp_name, cfg.exp_name + "_swa128")

        fused_cfg = parse_opts_to_config(
            ["model.context_source=mtp_fused", "model.context_window=128"],
            load_config(recipe),
        )
        self.assertEqual(fused_cfg.model.context_source, "mtp_fused")
        self.assertEqual(fused_cfg.exp_name, cfg.exp_name + "_mtp_fused_swa128")

        base, opts = tiny_config()
        bad_src = opts.copy()
        bad_src.context_source = "target"
        with self.assertRaisesRegex(ValueError, "context_source"):
            build_draft_config(base, bad_src)
        for bad in (None, 0, -1, 5, True, "128"):
            cur = opts.copy()
            cur.context_window = bad
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_draft_config(base, cur)

        dcfg = build_draft_config(base, opts)
        self.assertEqual(dcfg.architectures, ["QwenDMTPContextModel"])
        self.assertEqual(dcfg.context_source, "mtp_hidden")
        self.assertEqual(dcfg.target_layer_ids, [])
        self.assertEqual(dcfg.block_size, 6)
        self.assertEqual(dcfg.known_prefix_tokens, 2)
        self.assertEqual(dcfg.layout, "hidden")
        self.assertTrue(dcfg.slot_input_norm)
        self.assertTrue(dcfg.sandwich_norm)
        self.assertTrue(dcfg.add_swa_attention_sink_bias)
        self.assertFalse(dcfg.is_causal)
        self.assertTrue(dcfg.use_sliding_window)
        self.assertEqual(dcfg.sliding_window, 8)
        self.assertEqual(dcfg.layer_types, ["sliding_attention", "sliding_attention"])
        self.assertEqual(dcfg.max_window_layers, 2)

        model = QwenDMTPContextModel(dcfg)
        self.assertEqual(model.first_prediction_slot, 0)
        self.assertEqual(tuple(model.fc.weight.shape), (base.hidden_size, base.hidden_size))
        self.assertIsNone(model.mtp_prefix_conditioner)
        torch.testing.assert_close(model.slot_input_norm.weight, torch.full((base.hidden_size,), 0.002))
        for layer in model.layers:
            torch.testing.assert_close(layer.attention_output_norm.weight, torch.full((base.hidden_size,), 0.04364))
            torch.testing.assert_close(layer.mlp_output_norm.weight, torch.full((base.hidden_size,), 0.03086))
            torch.testing.assert_close(layer.self_attn.attention_sink_bias, torch.zeros(base.num_attention_heads))
            self.assertTrue(layer.self_attn.use_fp32_rotary)

        # Verify DMTPContext's 6 slots match DMTPswa's slots[1:] (Slot 0 == dmtpswa Slot 1, Slots 1..5 == MASK).
        swa_opts = load_config("config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py").model
        swa_opts.update(
            target_layer_ids=[0], num_draft_layers=2, mask_token_id=30, selector_rank=4,
            top_k=3, conv_group_size=4, num_anchors=1, loss_chunk_anchors=1, context_window=8,
        )
        swa_model = QwenDMTPSWAModel(build_dmtpswa_config(base, swa_opts))
        with torch.no_grad():
            swa_model.embed_tokens.weight.copy_(model.embed_tokens.weight)
            swa_model.prev_norm.weight.copy_(model.prev_norm.weight)
            swa_model.emb_norm.weight.copy_(model.emb_norm.weight)
            swa_model.prev_proj.weight.copy_(model.prev_proj.weight)
            swa_model.slot_input_norm.weight.copy_(model.slot_input_norm.weight)

        torch.manual_seed(301)
        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mtp_h = torch.randn(1, 1, base.hidden_size)
        prev_h = torch.randn(1, 1, base.hidden_size)
        ctx_slots = model._slot_inputs(ids, anchor, keep, mtp_h)
        swa_slots = swa_model._slot_inputs(ids, anchor, keep, mtp_h, prev_projected=prev_h)
        self.assertEqual(ctx_slots.shape, (1, 6, base.hidden_size))
        torch.testing.assert_close(ctx_slots, swa_slots[:, 1:, :], rtol=1e-5, atol=1e-6)

    def test_causality_swa_window_supervision_and_gradients(self):
        torch.manual_seed(307)
        base, opts = tiny_config(context_window=8, num_draft_layers=2)
        model = QwenDMTPContextModel(build_draft_config(base, opts))
        model.set_embedding_head_trainable(False)

        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher_last = torch.randn(1, 20, base.hidden_size)
        # Left-padded by 1: index 0 is pad; index k in 1..19 holds MTP output for (h_{k-1}, t_k).
        mtp = torch.randn(1, 20, base.hidden_size, requires_grad=True)
        with torch.no_grad():
            mtp[:, 0].zero_()

        # For anchor=12, context is mtp_context[0..11] == mtp[1..12].
        # Query-relative SWA with W=8 at slot 0 (pos 12) sees kv_idx in [5, 11] == mtp[6..12].
        # Therefore:
        #   - mtp[:, :6] (kv_idx < 5, outside SWA window) must have ZERO effect
        #   - mtp[:, 13:] (kv_idx >= 12, strictly future after A) must have ZERO effect
        #   - mtp[:, 6:12] (inside SWA window) and mtp[:, 12] (m_{11}, last context + slot 0) MUST affect loss.
        pert_left = mtp.detach().clone()
        pert_left[:, :6] += 100.0
        pert_future = mtp.detach().clone()
        pert_future[:, 13:] += 100.0
        pert_inside = mtp.detach().clone()
        pert_inside[:, 6:12] += 1.0
        pert_anchor = mtp.detach().clone()
        pert_anchor[:, 12:13] += 1.0

        with patch("deepspec.modeling.dmtpcontext.modeling.sample_anchor_positions",
                   return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
            outputs = model(ids, mask, teacher_last, mtp)
            # All 6 slots (T2..T7) are supervised -> slot_stats has 6 columns.
            self.assertEqual(outputs[2].shape, (3, 6))
            loss = compute_loss(outputs, model.config)
            loss.backward()
            loss_left = compute_loss(model(ids, mask, teacher_last, pert_left), model.config)
            loss_future = compute_loss(model(ids, mask, teacher_last, pert_future), model.config)
            loss_inside = compute_loss(model(ids, mask, teacher_last, pert_inside), model.config)
            loss_anchor = compute_loss(model(ids, mask, teacher_last, pert_anchor), model.config)

        torch.testing.assert_close(loss.detach(), loss_left.detach(), rtol=0, atol=0)
        torch.testing.assert_close(loss.detach(), loss_future.detach(), rtol=0, atol=0)
        self.assertGreater((loss.detach() - loss_inside.detach()).abs().item(), 1e-4)
        self.assertGreater((loss.detach() - loss_anchor.detach()).abs().item(), 1e-4)
        self.assertIsNone(mtp.grad)

        for param in (
            model.fc.weight,
            model.hidden_norm.weight,
            model.prev_proj.weight,
            model.prev_norm.weight,
            model.emb_norm.weight,
            model.slot_input_norm.weight,
            model.selector.projection.weight,
        ):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        for layer in model.layers:
            for param in (
                layer.self_attn.q_proj.weight,
                layer.self_attn.k_proj.weight,
                layer.self_attn.v_proj.weight,
                layer.self_attn.k_norm.weight,
                layer.self_attn.attention_sink_bias,
                layer.attention_output_norm.weight,
                layer.mlp_output_norm.weight,
            ):
                self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertIsNone(model.embed_tokens.weight.grad)
        self.assertIsNone(model.lm_head.weight.grad)

    def test_mtp_fused_context_source_isolation_and_resume(self):
        torch.manual_seed(309)
        base, opts = tiny_config(context_window=8, num_draft_layers=2, context_source="mtp_fused")
        model = QwenDMTPContextModel(build_draft_config(base, opts))
        model.set_embedding_head_trainable(False)

        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher_last = torch.randn(1, 20, base.hidden_size)
        mtp_hidden = torch.randn(1, 20, base.hidden_size)
        mtp_fused = torch.randn(1, 20, base.hidden_size)
        mtp_hidden[:, 0].zero_()
        mtp_fused[:, 0].zero_()

        with patch("deepspec.modeling.dmtpcontext.modeling.sample_anchor_positions",
                   return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
            with self.assertRaisesRegex(ValueError, "mtp_context_states"):
                model(ids, mask, teacher_last, mtp_hidden)

            base_loss = compute_loss(
                model(ids, mask, teacher_last, mtp_hidden, mtp_context_states=mtp_fused),
                model.config,
            )
            base_loss.backward()

            # Perturbing mtp_fused outside SWA window (<6) or future (>12) must have zero effect.
            fused_left = mtp_fused.clone()
            fused_left[:, :6] += 100.0
            fused_future = mtp_fused.clone()
            fused_future[:, 13:] += 100.0
            # Perturbing mtp_fused inside window [6..12] must change loss.
            fused_inside = mtp_fused.clone()
            fused_inside[:, 6:13] += 1.0
            # Perturbing historical mtp_hidden[:, :12] or [:, 13:] must have ZERO effect in mtp_fused mode
            # because historical context comes from mtp_fused; only mtp_hidden[:, 12] feeds Slot 0.
            hidden_non_anchor = mtp_hidden.clone()
            hidden_non_anchor[:, :12] += 100.0
            hidden_non_anchor[:, 13:] += 100.0
            hidden_anchor = mtp_hidden.clone()
            hidden_anchor[:, 12:13] += 1.0

            l_fused_left = compute_loss(model(ids, mask, teacher_last, mtp_hidden, fused_left), model.config)
            l_fused_future = compute_loss(model(ids, mask, teacher_last, mtp_hidden, fused_future), model.config)
            l_fused_inside = compute_loss(model(ids, mask, teacher_last, mtp_hidden, fused_inside), model.config)
            l_hidden_non_anchor = compute_loss(
                model(ids, mask, teacher_last, hidden_non_anchor, mtp_fused), model.config
            )
            l_hidden_anchor = compute_loss(
                model(ids, mask, teacher_last, hidden_anchor, mtp_fused), model.config
            )

        torch.testing.assert_close(base_loss.detach(), l_fused_left.detach(), rtol=0, atol=0)
        torch.testing.assert_close(base_loss.detach(), l_fused_future.detach(), rtol=0, atol=0)
        torch.testing.assert_close(base_loss.detach(), l_hidden_non_anchor.detach(), rtol=0, atol=0)
        self.assertGreater((base_loss.detach() - l_fused_inside.detach()).abs().item(), 1e-4)
        self.assertGreater((base_loss.detach() - l_hidden_anchor.detach()).abs().item(), 1e-4)

        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            loaded = QwenDMTPContextModel.from_pretrained(temp, attn_implementation="flex_attention")
            self.assertEqual(loaded.config.context_source, "mtp_fused")
            hidden_opts = opts.copy()
            hidden_opts.context_source = "mtp_hidden"
            with self.assertRaisesRegex(ValueError, "context_source"):
                build_draft_config(base, hidden_opts, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            with self.assertRaisesRegex(ValueError, "context_source"):
                load_resume_draft_model(
                    resume_checkpoint_dir=temp,
                    draft_model=QwenDMTPContextModel(build_draft_config(base, hidden_opts)),
                    device="cpu",
                    precision_dtype=torch.float32,
                    global_rank=0,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_flex_attention_sink_matches_cpu_reference_with_padding(self):
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(311)
        base, opts = tiny_config(
            context_window=8,
            num_draft_layers=2,
            num_anchors=16,
            loss_chunk_anchors=16,
        )
        cpu_model = QwenDMTPContextModel(build_draft_config(base, opts))
        cpu_model.set_embedding_head_trainable(False)
        with torch.no_grad():
            cpu_model.layers[0].self_attn.attention_sink_bias.copy_(torch.tensor([0.5, -0.7]))
            cpu_model.layers[1].self_attn.attention_sink_bias.copy_(torch.tensor([-0.3, 1.2]))

        cuda_model = QwenDMTPContextModel(build_draft_config(base, opts))
        cuda_model.load_state_dict(cpu_model.state_dict(), strict=True)
        cuda_model.set_embedding_head_trainable(False)
        cuda_model = cuda_model.cuda()

        ids = torch.arange(64)[None] % base.vocab_size
        anchors = torch.tensor([[12, 20, 28, 36, 44, 52, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
        keep = torch.tensor([[True] * 6 + [False] * 10])
        mask = torch.ones_like(ids)
        teacher_last = torch.randn(1, 64, base.hidden_size)
        mtp = torch.randn_like(teacher_last)

        with patch("deepspec.modeling.dmtpcontext.modeling.sample_anchor_positions",
                   return_value=(anchors, keep)), torch.compiler.set_stance("force_eager"):
            cpu_loss = compute_loss(cpu_model(ids, mask, teacher_last, mtp), cpu_model.config)
            cpu_loss.backward()

        with patch("deepspec.modeling.dmtpcontext.modeling.sample_anchor_positions",
                   return_value=(anchors.cuda(), keep.cuda())):
            cuda_loss = compute_loss(
                cuda_model(ids.cuda(), mask.cuda(), teacher_last.cuda(), mtp.cuda()),
                cuda_model.config,
            )
            cuda_loss.backward()

        self.assertTrue(torch.isfinite(cuda_loss))
        torch.testing.assert_close(cuda_loss.cpu(), cpu_loss, rtol=1e-4, atol=1e-4)
        for i in (0, 1):
            g_cuda = cuda_model.layers[i].self_attn.attention_sink_bias.grad.cpu()
            g_cpu = cpu_model.layers[i].self_attn.attention_sink_bias.grad
            self.assertTrue(torch.isfinite(g_cuda).all())
            torch.testing.assert_close(g_cuda, g_cpu, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            cuda_model.fc.weight.grad.cpu(), cpu_model.fc.weight.grad, rtol=1e-4, atol=1e-4
        )

    def test_save_reload_and_resume_validation(self):
        torch.manual_seed(317)
        base, opts = tiny_config(context_window=8, num_draft_layers=2)
        model = QwenDMTPContextModel(build_draft_config(base, opts))
        with torch.no_grad():
            model.layers[0].self_attn.attention_sink_bias.fill_(0.42)
            model.slot_input_norm.weight.fill_(0.005)

        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher_last = torch.randn(1, 20, base.hidden_size)
        mtp = torch.randn_like(teacher_last)

        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            self.assertEqual(build_draft_config(base, opts, resume_dir=temp).context_window, 8)
            loaded = QwenDMTPContextModel.from_pretrained(temp, attn_implementation="flex_attention")
            self.assertEqual(loaded.first_prediction_slot, 0)
            torch.testing.assert_close(
                loaded.layers[0].self_attn.attention_sink_bias,
                model.layers[0].self_attn.attention_sink_bias,
            )
            with patch("deepspec.modeling.dmtpcontext.modeling.sample_anchor_positions",
                       return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                out_a = compute_loss(model(ids, mask, teacher_last, mtp), model.config)
                out_b = compute_loss(loaded(ids, mask, teacher_last, mtp), loaded.config)
            torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)

            other = opts.copy()
            other.context_window = 16
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_draft_config(base, other, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            with self.assertRaisesRegex(ValueError, "context_window"):
                load_resume_draft_model(
                    resume_checkpoint_dir=temp,
                    draft_model=QwenDMTPContextModel(build_draft_config(base, other)),
                    device="cpu",
                    precision_dtype=torch.float32,
                    global_rank=0,
                )

            # Reject cross-architecture resume with both DMTPSWA and DMTP.
            swa_opts = load_config("config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py").model
            swa_opts.update(target_layer_ids=[0], num_draft_layers=2, mask_token_id=30, selector_rank=4,
                            top_k=3, conv_group_size=4, num_anchors=1, loss_chunk_anchors=1, context_window=8)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_dmtpswa_config(base, swa_opts, resume_dir=temp)
            swa_dir = Path(temp) / "dmtpswa"
            QwenDMTPSWAModel(build_dmtpswa_config(base, swa_opts)).save_pretrained(swa_dir)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_draft_config(base, opts, resume_dir=swa_dir)

            dmtp_opts = load_config("config/dmtp/dmtp_qwen3_8_27b_4k.py").model
            dmtp_opts.update(target_layer_ids=[0], num_draft_layers=2, mask_token_id=30, selector_rank=4,
                             top_k=3, conv_group_size=4, num_anchors=1, loss_chunk_anchors=1)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_dmtp_config(base, dmtp_opts, resume_dir=temp)
            dmtp_dir = Path(temp) / "dmtp"
            QwenDMTPResidualModel(build_dmtp_config(base, dmtp_opts)).save_pretrained(dmtp_dir)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_draft_config(base, opts, resume_dir=dmtp_dir)
