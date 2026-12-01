import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from deepspec.modeling.mtp.loss import compute_mtp7_loss
from deepspec.modeling.mtp.qwen3.attention import attend_to_sources, causal_prefix_mask
from deepspec.trainer.ckpt_manager import load_resume_draft_model
from deepspec.utils.config import load_config


def tiny_trainer():
    recipe = load_config("config/mtp7/mtp7_qwen3_8_27b_4k.py")
    recipe.model.loss_chunk_tokens = 3
    config = Qwen3_5TextConfig(
        vocab_size=48, hidden_size=16, intermediate_size=32, head_dim=8,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        layer_types=["linear_attention", "full_attention"], linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=1, linear_num_value_heads=2,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                         "partial_rotary_factor": 1., "mrope_section": [1, 1, 2]},
    )
    target = Qwen3_5ForCausalLM(config).eval()
    trainer = object.__new__(recipe.train.trainer_cls)
    trainer.target_backbone = target.base_model
    trainer.precision_dtype = torch.float32
    trainer.model = trainer.draft_model = trainer._build_draft_model(target_config=config, model_args=recipe.model)
    trainer.model.initialize_embeddings_and_head(embed_tokens=target.get_input_embeddings(),
                                                lm_head=target.get_output_embeddings())
    return trainer, target


class TestMTP7(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_joint_attention_and_gradients(self):
        length = 131  # Cross a full sparse block and end on a partial one.
        query = torch.randn(1, 4, length, 8, requires_grad=True)
        sources = [(torch.randn(1, 2, length, 8, requires_grad=True),
                    torch.randn(1, 2, length, 8, requires_grad=True)) for _ in range(7)]
        mask = causal_prefix_mask(length, query.device)
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        diagonal = torch.eye(length, dtype=torch.bool)
        for step in (1, 2, 7):
            actual = attend_to_sources(query, sources[:step], mask)
            key, value = [torch.cat(tensors, dim=2).repeat_interleave(2, dim=1)
                          for tensors in zip(*sources[:step])]
            visible = torch.cat([causal] + [diagonal] * (step - 1), dim=1)
            expected = F.scaled_dot_product_attention(query, key, value, attn_mask=visible)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            params = (query, *[tensor for source in sources[:step] for tensor in source])
            gradient = torch.randn_like(expected)
            for got, want in zip(torch.autograd.grad(actual, params, gradient),
                                 torch.autograd.grad(expected, params, gradient)):
                torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-5)

    def test_training_alignment_and_resume(self):
        trainer, target = tiny_trainer()
        model = trainer.model
        ids = torch.randint(0, 48, (2, 17))
        attention = torch.ones_like(ids)
        attention[1, 12:] = 0
        mask = torch.ones_like(ids)
        mask[0, 5:7] = 0
        batch = dict(input_ids=ids, attention_mask=attention, loss_mask=mask)
        prepared = trainer._prepare_training_batch(batch)
        teacher = prepared["target_last_hidden_states"]
        with torch.no_grad():
            torch.testing.assert_close(model.lm_head(teacher), target(ids, attention_mask=attention).logits)

        norm_outputs, previous_inputs, token_inputs, rope_positions = [], [], [], []
        handles = [
            model.output_norm.register_forward_hook(lambda m, args, out: norm_outputs.append(out)),
            model.prev_norm.register_forward_pre_hook(lambda m, args: previous_inputs.append(args[0])),
            model.embed_tokens.register_forward_pre_hook(lambda m, args: token_inputs.append(args[0])),
            model.rotary_emb.register_forward_pre_hook(lambda m, args: rope_positions.append(args[1])),
        ]
        sums, counts = model(**prepared)
        for handle in handles:
            handle.remove()
        config = model.config
        loss = compute_mtp7_loss((sums, counts), config.ce_weights, config.tv_weights)
        length = ids.size(1) - 2
        self.assertEqual(len(norm_outputs), 7)
        torch.testing.assert_close(previous_inputs[0], teacher[:, :length])
        expected = torch.zeros_like(loss)
        for index, hidden in enumerate(norm_outputs):
            step = index + 1
            n = ids.size(1) - step - 1
            if index:
                self.assertIs(previous_inputs[index], norm_outputs[index - 1])
            torch.testing.assert_close(token_inputs[index][:, :n], ids[:, step:-1])
            torch.testing.assert_close(rope_positions[index], torch.arange(length)[None, :] + index)
            valid = (mask & attention)[:, 1:].unfold(1, step + 1, 1).all(dim=-1)
            self.assertEqual(valid.sum(), counts[index])
            logits = model.lm_head(hidden[:, :n])[valid]
            teacher_logits = model.lm_head(teacher[:, step:-1])[valid]
            ce = F.cross_entropy(logits, ids[:, step + 1:][valid], reduction="sum")
            tv = (logits.softmax(-1) - teacher_logits.softmax(-1)).abs().sum() / 2
            top1 = (logits.argmax(-1) == teacher_logits.argmax(-1)).sum()
            torch.testing.assert_close(sums[:, index], torch.stack((ce, tv, top1)))
            expected += (ce * config.ce_weights[index] + tv * config.tv_weights[index]) / valid.sum().clamp_min(1)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        for got, want in zip(torch.autograd.grad(loss, params, retain_graph=True),
                             torch.autograd.grad(expected, params)):
            torch.testing.assert_close(got, want)
        optimizer = torch.optim.AdamW(params, lr=1e-3)
        trainer.run_batch(prepared).backward()
        self.assertIsNone(model.lm_head.weight.grad)
        self.assertIsNone(model.embed_tokens.weight.grad)
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            state_path = Path(directory, "training_state.rank0.pt")
            torch.save(optimizer.state_dict(), state_path)
            reloaded = load_resume_draft_model(
                resume_checkpoint_dir=directory, draft_model=model, device="cpu",
                precision_dtype=torch.float32, global_rank=0,
            )
            resumed_optimizer = torch.optim.AdamW(p for p in reloaded.parameters() if p.requires_grad)
            resumed_optimizer.load_state_dict(torch.load(state_path, weights_only=True))
            for draft, opt in ((model, optimizer), (reloaded, resumed_optimizer)):
                opt.zero_grad()
                trainer.model = trainer.draft_model = draft
                trainer.run_batch(prepared).backward()
                opt.step()
            for got, want in zip(model.parameters(), reloaded.parameters()):
                torch.testing.assert_close(got, want)

    def test_empty_supervision_padding_and_document_isolation(self):
        trainer, _ = tiny_trainer()
        ids = torch.randint(0, 48, (2, 12))
        attention = torch.ones_like(ids)
        attention[0, 9:] = 0
        mask = torch.ones_like(ids)
        mask[1] = 0

        def outputs(ids, mask):
            batch = trainer._prepare_training_batch(dict(input_ids=ids, attention_mask=attention, loss_mask=mask))
            return trainer.model(**batch)

        original = outputs(ids, mask)
        ids[1] = 0
        ids[0, 9:] = 0
        changed = outputs(ids, mask)
        for a, b in zip(original, changed):
            torch.testing.assert_close(a, b)
        sums, counts = outputs(ids, mask * 0)
        self.assertEqual(counts.sum(), 0)
        self.assertEqual(sums.sum(), 0)
        sums.sum().backward()
        for param in trainer.model.parameters():
            if param.requires_grad:
                self.assertEqual(param.grad.abs().sum(), 0)

    def test_bf16_and_future_tokens(self):
        trainer, _ = tiny_trainer()
        trainer.model.to(torch.bfloat16)
        ids = torch.randint(0, 48, (1, 16))
        valid = torch.ones_like(ids)
        batch = dict(input_ids=ids, attention_mask=valid, loss_mask=valid)

        def forward():
            hidden = []
            prepared = trainer._prepare_training_batch(batch)
            prepared["target_last_hidden_states"] = prepared["target_last_hidden_states"].bfloat16()
            handle = trainer.model.output_norm.register_forward_hook(
                lambda module, args, output: hidden.append(output.detach().clone())
            )
            try:
                loss = trainer.run_batch(prepared)
            finally:
                handle.remove()
            return hidden, loss

        before, _ = forward()
        ids[:, 12:] = (ids[:, 12:] + 1) % 48
        after, loss = forward()
        for step, (first, second) in enumerate(zip(before, after), start=1):
            torch.testing.assert_close(first[:, :12 - step], second[:, :12 - step])
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for param in trainer.model.parameters():
            if param.requires_grad:
                self.assertTrue(torch.isfinite(param.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "requires the CUDA FlexAttention kernel")
    def test_cuda_prefix_and_diagonal_backward(self):
        device = torch.device("cuda")
        length = 139
        query = torch.randn(1, 4, length, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        sources = [(torch.randn_like(query[:, :2], requires_grad=True),
                    torch.randn_like(query[:, :2], requires_grad=True)) for _ in range(7)]
        actual = attend_to_sources(query, sources, causal_prefix_mask(length, device))
        key, value = [torch.cat(tensors, 2).repeat_interleave(2, dim=1).float() for tensors in zip(*sources)]
        diagonal = torch.eye(length, dtype=torch.bool, device=device)
        visible = torch.cat([torch.ones_like(diagonal).tril()] + [diagonal] * 6, dim=1)
        expected = F.scaled_dot_product_attention(query.float(), key, value, attn_mask=visible)
        torch.testing.assert_close(actual.float(), expected, atol=0.015, rtol=0.015)
        grad = torch.randn_like(actual)
        params = (query, *[x for source in sources for x in source])
        for got, want in zip(torch.autograd.grad(actual, params, grad),
                             torch.autograd.grad(expected, params, grad.float())):
            torch.testing.assert_close(got, want, atol=0.04, rtol=0.04)
