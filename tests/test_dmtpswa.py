import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.modeling.dmtp_residual.config import build_draft_config as build_dmtp_config
from deepspec.modeling.dmtp_residual.modeling import QwenDMTPResidualModel
from deepspec.modeling.dmtpswa.config import build_draft_config
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.trainer.ckpt_manager import load_resume_draft_model
from deepspec.utils.config import load_config, parse_opts_to_config


def tiny_config(**overrides):
    opts = load_config("config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py").model
    opts.update(
        target_layer_ids=[0],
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


class TestDMTPSWA(unittest.TestCase):
    def test_base_config_bakes_in_unshared_swa_defaults(self):
        recipe = "config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py"
        cfg = parse_opts_to_config([], load_config(recipe))
        self.assertEqual(cfg.model.block_size, 7)
        self.assertEqual(cfg.model.context_window, 2048)
        for removed_toggle in (
            "layout",
            "slot_input_norm",
            "sandwich_norm",
            "shared_context_kv",
            "add_swa_attention_sink_bias",
        ):
            self.assertNotIn(removed_toggle, cfg.model)

        swa128 = parse_opts_to_config(["model.context_window=128"], load_config(recipe))
        self.assertEqual(swa128.model.context_window, 128)
        self.assertEqual(swa128.exp_name, cfg.exp_name + "_swa128")

        base, opts = tiny_config()
        for bad in (None, 0, -1, 6, True, "128"):
            cur = opts.copy()
            cur.context_window = bad
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_draft_config(base, cur)

        dcfg = build_draft_config(base, opts)
        self.assertEqual(dcfg.architectures, ["QwenDMTPSWAModel"])
        self.assertEqual(dcfg.layout, "hidden")
        self.assertTrue(dcfg.slot_input_norm)
        self.assertTrue(dcfg.sandwich_norm)
        self.assertTrue(dcfg.add_swa_attention_sink_bias)
        self.assertFalse(dcfg.is_causal)
        self.assertTrue(dcfg.use_sliding_window)
        self.assertEqual(dcfg.sliding_window, 8)
        self.assertEqual(dcfg.layer_types, ["sliding_attention", "sliding_attention"])
        self.assertEqual(dcfg.max_window_layers, 2)

        model = QwenDMTPSWAModel(dcfg)
        self.assertEqual(model.first_prediction_slot, 1)
        self.assertIsNone(model.mtp_prefix_conditioner)
        torch.testing.assert_close(model.slot_input_norm.weight, torch.full((base.hidden_size,), 0.002))
        for layer in model.layers:
            torch.testing.assert_close(layer.attention_output_norm.weight, torch.full((base.hidden_size,), 0.04364))
            torch.testing.assert_close(layer.mlp_output_norm.weight, torch.full((base.hidden_size,), 0.03086))
            torch.testing.assert_close(layer.self_attn.attention_sink_bias, torch.zeros(base.num_attention_heads))
            self.assertTrue(layer.self_attn.use_fp32_rotary)

    def test_per_layer_context_kv_swa_and_sink_gradients(self):
        torch.manual_seed(201)
        base, opts = tiny_config(context_window=8, num_draft_layers=2)
        model = QwenDMTPSWAModel(build_draft_config(base, opts))
        model.set_embedding_head_trainable(False)

        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher = torch.randn(1, 20, base.hidden_size, requires_grad=True)
        mtp = torch.randn(1, 20, base.hidden_size, requires_grad=True)

        # Verify BOTH Layer 0 and Layer 1 independently project the 20-token context AND 7 draft slots.
        k_shapes = [[], []]
        v_shapes = [[], []]
        hooks = []
        for idx in (0, 1):
            hooks.append(
                model.layers[idx].self_attn.k_proj.register_forward_pre_hook(
                    lambda _m, args, i=idx: k_shapes[i].append(tuple(args[0].shape))
                )
            )
            hooks.append(
                model.layers[idx].self_attn.v_proj.register_forward_pre_hook(
                    lambda _m, args, i=idx: v_shapes[i].append(tuple(args[0].shape))
                )
            )

        cutoff = 12 - 8 + 1  # query-relative SWA left reach for slot 0: [5, 12)
        perturbed = teacher.detach().clone()
        perturbed[:, :cutoff] += 100.0
        try:
            with patch("deepspec.modeling.dmtpswa.modeling.sample_anchor_positions",
                       return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                loss = compute_loss(model(ids, teacher, mask, teacher.detach(), mtp), model.config)
                loss.backward()
                loss_perturbed = compute_loss(
                    model(ids, perturbed, mask, teacher.detach(), mtp), model.config
                )
        finally:
            for h in hooks:
                h.remove()

        expected_shapes = [
            (1, 20, base.hidden_size),
            (1, 7, base.hidden_size),
            (1, 20, base.hidden_size),
            (1, 7, base.hidden_size),
        ]
        self.assertEqual(k_shapes[0], expected_shapes)
        self.assertEqual(v_shapes[0], expected_shapes)
        self.assertEqual(k_shapes[1], expected_shapes)
        self.assertEqual(v_shapes[1], expected_shapes)
        torch.testing.assert_close(loss.detach(), loss_perturbed.detach(), rtol=0, atol=0)
        torch.testing.assert_close(teacher.grad[:, :cutoff], torch.zeros_like(teacher.grad[:, :cutoff]))
        self.assertGreater(teacher.grad[:, cutoff:12].abs().sum().item(), 0)
        self.assertIsNone(mtp.grad)

        for param in (
            model.fc.weight,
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

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_flex_attention_sink_matches_cpu_reference_with_padding(self):
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(209)
        base, opts = tiny_config(
            context_window=8,
            num_draft_layers=2,
            num_anchors=16,
            loss_chunk_anchors=16,
        )
        cpu_model = QwenDMTPSWAModel(build_draft_config(base, opts))
        cpu_model.set_embedding_head_trainable(False)
        with torch.no_grad():
            cpu_model.layers[0].self_attn.attention_sink_bias.copy_(torch.tensor([0.5, -0.7]))
            cpu_model.layers[1].self_attn.attention_sink_bias.copy_(torch.tensor([-0.3, 1.2]))

        cuda_model = QwenDMTPSWAModel(build_draft_config(base, opts))
        cuda_model.load_state_dict(cpu_model.state_dict(), strict=True)
        cuda_model.set_embedding_head_trainable(False)
        cuda_model = cuda_model.cuda()

        ids = torch.arange(64)[None] % base.vocab_size
        anchors = torch.tensor([[12, 20, 28, 36, 44, 52, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
        keep = torch.tensor([[True] * 6 + [False] * 10])
        mask = torch.ones_like(ids)
        teacher = torch.randn(1, 64, base.hidden_size)
        mtp = torch.randn_like(teacher)

        with patch("deepspec.modeling.dmtpswa.modeling.sample_anchor_positions",
                   return_value=(anchors, keep)), torch.compiler.set_stance("force_eager"):
            cpu_loss = compute_loss(cpu_model(ids, teacher, mask, teacher, mtp), cpu_model.config)
            cpu_loss.backward()

        with patch("deepspec.modeling.dmtpswa.modeling.sample_anchor_positions",
                   return_value=(anchors.cuda(), keep.cuda())):
            cuda_loss = compute_loss(
                cuda_model(ids.cuda(), teacher.cuda(), mask.cuda(), teacher.cuda(), mtp.cuda()),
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
            cuda_model.fc.weight.grad.cpu(), cpu_model.fc.weight.grad, rtol=1e-3, atol=1e-3
        )

    def test_save_reload_and_resume_validation(self):
        torch.manual_seed(213)
        base, opts = tiny_config(context_window=8, num_draft_layers=2)
        model = QwenDMTPSWAModel(build_draft_config(base, opts))
        with torch.no_grad():
            model.layers[0].self_attn.attention_sink_bias.fill_(0.42)
            model.slot_input_norm.weight.fill_(0.005)

        ids = torch.arange(20)[None]
        anchor, keep = torch.tensor([[12]]), torch.tensor([[True]])
        mask = torch.ones_like(ids)
        teacher = torch.randn(1, 20, base.hidden_size)
        mtp = torch.randn_like(teacher)

        with tempfile.TemporaryDirectory() as temp:
            model.save_pretrained(temp)
            self.assertEqual(build_draft_config(base, opts, resume_dir=temp).context_window, 8)
            loaded = QwenDMTPSWAModel.from_pretrained(temp, attn_implementation="flex_attention")
            torch.testing.assert_close(
                loaded.layers[0].self_attn.attention_sink_bias,
                model.layers[0].self_attn.attention_sink_bias,
            )
            with patch("deepspec.modeling.dmtpswa.modeling.sample_anchor_positions",
                       return_value=(anchor, keep)), torch.compiler.set_stance("force_eager"):
                out_a = compute_loss(model(ids, teacher, mask, teacher, mtp), model.config)
                out_b = compute_loss(loaded(ids, teacher, mask, teacher, mtp), loaded.config)
            torch.testing.assert_close(out_a, out_b, rtol=0, atol=0)

            other = opts.copy()
            other.context_window = 16
            with self.assertRaisesRegex(ValueError, "context_window"):
                build_draft_config(base, other, resume_dir=temp)
            Path(temp, "training_state.rank0.pt").touch()
            with self.assertRaisesRegex(ValueError, "context_window"):
                load_resume_draft_model(
                    resume_checkpoint_dir=temp,
                    draft_model=QwenDMTPSWAModel(build_draft_config(base, other)),
                    device="cpu",
                    precision_dtype=torch.float32,
                    global_rank=0,
                )

            # Reject cross-architecture resume between DMTPSWA and DMTP.
            dmtp_opts = load_config("config/dmtp/dmtp_qwen3_8_27b_4k.py").model
            dmtp_opts.update(target_layer_ids=[0], num_draft_layers=2, mask_token_id=30, selector_rank=4,
                             top_k=3, conv_group_size=4, num_anchors=1, loss_chunk_anchors=1)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_dmtp_config(base, dmtp_opts, resume_dir=temp)
            dmtp_dir = Path(temp) / "dmtp"
            QwenDMTPResidualModel(build_dmtp_config(base, dmtp_opts)).save_pretrained(dmtp_dir)
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_draft_config(base, opts, resume_dir=dmtp_dir)
