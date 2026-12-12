import copy
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.modeling.dmtpmla import QwenDMTPMLAModel, build_draft_config
from deepspec.modeling.dmtpswa import build_draft_config as build_swa_config
from deepspec.modeling.dspark.common import create_dspark_attention_mask
from deepspec.utils.config import load_config, parse_opts_to_config


RECIPE = "config/dmtpmla/dmtpmla_qwen3_8_27b_4k.py"


def tiny_config():
    opts = load_config(RECIPE).model
    opts.update(target_layer_ids=[0], num_draft_layers=2, mask_token_id=30, selector_rank=4,
                top_k=3, conv_group_size=4, num_anchors=2, loss_chunk_anchors=1, context_window=8,
                num_attention_heads=2, q_lora_rank=12, kv_lora_rank=8, qk_nope_head_dim=8,
                qk_rope_head_dim=4, v_head_dim=6)
    base = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48, head_dim=16,
                       num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2)
    return base, opts


class TestDMTPMLA(unittest.TestCase):
    def test_recipe_draft_heads_and_query_rank(self):
        base, opts = tiny_config()
        recipe = load_config(RECIPE).model
        opts.update(num_attention_heads=recipe.num_attention_heads, q_lora_rank=recipe.q_lora_rank)
        model = QwenDMTPMLAModel(build_draft_config(base, opts))
        attn = model.layers[0].self_attn
        self.assertEqual(attn.q_down.out_features, 768)
        self.assertEqual(attn.num_attention_heads, 32)
        self.assertEqual(attn.q_up.weight.shape, (32 * model.config.head_dim, 768))
        self.assertEqual(base.num_attention_heads, 2)

    def test_recipe_and_resume(self):
        cfg = parse_opts_to_config(["model.context_window=128"], load_config(RECIPE))
        self.assertTrue(cfg.exp_name.endswith("_swa128"))
        self.assertEqual(cfg.model.kv_lora_rank, 512)
        base, opts = tiny_config()
        model = QwenDMTPMLAModel(build_draft_config(base, opts))
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = QwenDMTPMLAModel.from_pretrained(path, attn_implementation="flex_attention")
            restored.apply_resume_config(build_draft_config(base, opts, resume_dir=path))
            torch.testing.assert_close(restored.state_dict(), model.state_dict())
            with self.assertRaisesRegex(ValueError, "different draft architecture"):
                build_swa_config(base, opts, resume_dir=path)
            opts.kv_lora_rank = 16
            with self.assertRaisesRegex(ValueError, "kv_lora_rank"):
                build_draft_config(base, opts, resume_dir=path)
            opts.qk_rope_head_dim = 3
            with self.assertRaisesRegex(ValueError, "qk_rope_head_dim"):
                build_draft_config(base, opts)

    def test_shared_context_fixed_window_and_training(self):
        torch.manual_seed(43)
        model = QwenDMTPMLAModel(build_draft_config(*tiny_config()))
        model.set_embedding_head_trainable(False)
        calls = []

        def capture(module, args):
            calls.append((module, args[0].size(1)))

        model.context_kv.register_forward_pre_hook(capture)
        for layer in model.layers:
            layer.self_attn.slot_kv.register_forward_pre_hook(capture)
        attn = model.layers[0].self_attn
        self.assertIsNot(attn.kv_up.weight, model.layers[1].self_attn.kv_up.weight)
        ids = torch.arange(20)[None]
        teacher = torch.randn(1, 20, 32, requires_grad=True)
        anchors = torch.tensor([[12, 16]])
        keep = torch.tensor([[True, False]])
        with patch("deepspec.modeling.dmtpswa.modeling.sample_anchor_positions", return_value=(anchors, keep)), \
                patch.object(attn, "_attend", wraps=attn._attend) as attend, torch.compiler.set_stance("force_eager"):
            output = model(ids, teacher, torch.ones_like(ids), teacher.detach(), torch.randn_like(teacher))
            compute_loss(output, model.config).backward()
        self.assertEqual(calls, [(model.context_kv, 20)] + [(layer.self_attn.slot_kv, 14) for layer in model.layers])
        mask = attend.call_args.args[3]
        visible = mask.mask_mod(0, 0, torch.arange(14)[:, None], torch.arange(34)[None])
        expected = torch.zeros_like(visible)
        expected[:7, 4:12] = True
        expected[:7, 20:27] = True
        torch.testing.assert_close(visible, expected)
        self.assertEqual(teacher.grad[:, :4].abs().sum().item(), 0)
        self.assertEqual(teacher.grad[:, 12:].abs().sum().item(), 0)
        self.assertGreater(teacher.grad[:, 4].abs().sum().item(), 0)
        for param in [model.context_kv.down.weight, model.context_kv.norm.weight, model.selector.projection.weight]:
            self.assertGreater(param.grad.abs().sum().item(), 0)
        for layer in model.layers:
            for name, param in layer.self_attn.named_parameters():
                self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_equivalent_to_absorbed_mqa(self):
        torch.manual_seed(3)
        model = QwenDMTPMLAModel(build_draft_config(*tiny_config()))
        attn = model.layers[0].self_attn
        x = torch.randn(1, 7, 32, requires_grad=True)
        ctx = torch.randn(1, 12, 32, requires_grad=True)
        shared = model.context_kv(ctx)
        pos = torch.cat((torch.arange(12), torch.arange(10, 17)))[None]
        cos, sin = model.rotary_emb(x, pos)
        mask = create_dspark_attention_mask(anchor_positions=torch.tensor([[10]]),
            block_keep_mask=torch.tensor([[True]]), seq_len=12, block_size=7, device=x.device, context_window=8)
        actual, _ = attn(x, shared, (cos, sin), mask)

        # Reference uses single-head latent attention with K-up absorbed into Q.
        latent, pe = [torch.cat(pair, 1) for pair in zip(shared, attn.slot_kv(x))]
        wk, wv = attn.kv_up.weight.view(2, 14, 8).split((8, 6), 1)
        q = attn.q_up(attn.q_norm(attn.q_down(x))).view(1, 7, 2, 12).transpose(1, 2)
        q0, qp = q.split((8, 4), -1)
        qp = qp * cos[:, -7:] + rotate_half(qp) * sin[:, -7:]
        key = torch.cat((latent, pe * cos + rotate_half(pe) * sin), -1)
        scores = torch.cat((q0 @ wk, qp), -1) @ key.transpose(-1, -2) / (12 ** 0.5)
        scores[..., :2] = scores[..., 10:12] = -torch.inf
        sinks = attn.attention_sink_bias.view(1, 2, 1, 1).expand(1, 2, 7, 1)
        probs = torch.cat((scores, sinks), -1).softmax(-1)[..., :-1]
        ref = attn.o_proj(((probs @ latent) @ wv.transpose(-1, -2)).transpose(1, 2).flatten(2))
        torch.testing.assert_close(actual, ref)
        inputs = (ctx, x, attn.kv_up.weight, attn.attention_sink_bias)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs, retain_graph=True),
                                   torch.autograd.grad(ref.sum(), inputs))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_flex_with_recipe_head_dimensions(self):
        torch.manual_seed(42)
        base, opts = tiny_config()
        opts.update(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128, kv_lora_rank=512)
        cpu = QwenDMTPMLAModel(build_draft_config(base, opts))
        gpu = copy.deepcopy(cpu).to(device="cuda", dtype=torch.bfloat16)

        for seq_len, num_anchors in ((64, 16), (96, 8)):
            cpu.zero_grad(set_to_none=True)
            gpu.zero_grad(set_to_none=True)
            slots = torch.randn(1, num_anchors * 7, 32)
            ctx = torch.randn(1, seq_len, 32)
            anchors = torch.linspace(10, seq_len - 10, num_anchors).long()[None]
            keep = anchors < (seq_len - 14)
            positions = torch.cat((torch.arange(seq_len)[None], (anchors[..., None] + torch.arange(7)).flatten(1)), 1)

            def run(model, device, dtype):
                mask = create_dspark_attention_mask(
                    anchor_positions=anchors.to(device), block_keep_mask=keep.to(device),
                    seq_len=seq_len, block_size=7, device=device, context_window=8, window_mode="anchor",
                )
                out = model._run_layers(
                    position_ids=positions.to(device), attention_mask=mask,
                    target_hidden_states=ctx.to(device=device, dtype=dtype),
                    noise_embedding=slots.to(device=device, dtype=dtype),
                )
                out[..., 0].sum().backward()
                return (
                    out.detach().float().cpu(),
                    model.context_kv.down.weight.grad.float().cpu(),
                    model.layers[0].self_attn.kv_up.weight.grad.float().cpu(),
                    model.layers[0].self_attn.attention_sink_bias.grad.float().cpu(),
                    model.layers[0].attention_conv.base_kernel.grad.float().cpu(),
                )

            r_gpu = run(gpu, torch.device("cuda"), torch.bfloat16)
            r_cpu = run(cpu, torch.device("cpu"), torch.float32)
            for actual, expected in zip(r_gpu, r_cpu):
                torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
