import unittest

import torch

from deepspec.modeling.mtp.loss import _chunk_sums, project_step


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMTP7FusedLoss(unittest.TestCase):
    def test_loss_and_gradients_at_seven_offsets(self):
        from deepspec.modeling.mtp.fused_loss import CachedTeacherProjection

        # The reference projects different row counts. Compare both GEMMs in
        # IEEE FP32 even when another test imported train.py and enabled TF32.
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        generator = torch.Generator(device="cuda").manual_seed(11)
        head = torch.nn.Linear(24, 2051, bias=False, device="cuda").requires_grad_(False)
        teacher = torch.randn(3, 20, 24, device="cuda", generator=generator)
        tokens = torch.randint(2051, (3, 28), device="cuda", generator=generator)
        mask = torch.zeros((3, 28), dtype=torch.bool, device="cuda")
        mask[0, 2:6] = mask[0, 8:20] = mask[1, 4:11] = True
        length = teacher.shape[1] - 2
        valid = mask[:, 1:1 + length]
        cache = CachedTeacherProjection(head, teacher, valid & mask[:, 2:2 + length])
        for step in range(1, 8):
            draft = torch.randn(3, length, 24, device="cuda", generator=generator, requires_grad=True)
            valid = valid & mask[:, step + 1:step + 1 + length]
            labels = tokens[:, step + 1:step + 1 + length]
            got = cache.project_step(head, draft, labels, valid, step)
            want = project_step(head, draft, teacher[:, step:step + length], labels, valid, 3)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=2e-5)
            upstream = got.new_tensor([0.3, 1.2, 2.5])
            got_grad, = torch.autograd.grad(got, draft, upstream)
            want_grad, = torch.autograd.grad(want, draft, upstream)
            torch.testing.assert_close(got_grad, want_grad, rtol=1e-4, atol=2e-6)

        empty = torch.zeros_like(valid)
        cache = CachedTeacherProjection(head, teacher, empty)
        sums = cache.project_step(head, draft, labels, empty, 7)
        sums.sum().backward()
        self.assertEqual(sums.count_nonzero(), 0)
        self.assertEqual(draft.grad.count_nonzero(), 0)

    def test_bf16_logits_ties_and_large_values(self):
        from deepspec.modeling.mtp.fused_loss import _stats, _VocabularyLoss

        generator = torch.Generator(device="cuda").manual_seed(9)
        draft = torch.randn(4, 2051, device="cuda", generator=generator).bfloat16()
        draft[0, :].zero_()
        draft[1, [17, 2049]] = 80
        draft.requires_grad_()
        teacher = draft.detach().clone()
        teacher[1, 17] = -80
        labels = torch.tensor([1, 2049, 0, 2050], device="cuda")
        rows = torch.arange(4, device="cuda")
        got = _VocabularyLoss.apply(draft, teacher, rows, labels, *_stats(teacher))
        want = _chunk_sums(torch.nn.Identity(), draft, teacher, labels)
        torch.testing.assert_close(got, want, rtol=3e-6, atol=2e-5)
        for weights in ([0., 1., 0.], [0.3, 0.6, 0.], [0., 0., 1.]):
            upstream = draft.new_tensor(weights, dtype=torch.float32)
            actual, = torch.autograd.grad(got, draft, upstream, retain_graph=True)
            expected, = torch.autograd.grad(want, draft, upstream, retain_graph=True)
            torch.testing.assert_close(actual, expected, rtol=8e-3, atol=1e-7)
