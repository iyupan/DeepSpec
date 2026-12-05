import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from deepspec.modeling.dflash2.loss import chunk_loss, compute_loss
from deepspec.modeling.dmtp.loss import compute_dmtp7_loss
from deepspec.modeling.dspark.common import DSparkForwardOutput
from deepspec.modeling.dspark.loss import compute_dspark_loss
from deepspec.modeling.mtp.loss import compute_mtp7_loss
from deepspec.utils import metrics


class TestDraftMetrics(unittest.TestCase):
    def test_per_slot_metrics_across_microbatches(self):
        with tempfile.TemporaryDirectory() as temp:
            dist.init_process_group("gloo", init_method=Path(temp, "init").as_uri(),
                                    rank=0, world_size=1)
            try:
                for name in ("dspark", "dmtp7", "mtp7", "dflash2"):
                    with self.subTest(name=name):
                        metrics.reset()
                        self.check_slots(name)
            finally:
                metrics.reset()
                dist.destroy_process_group()

    def check_slots(self, name):
        counts = torch.zeros(7)
        distances = torch.zeros(7)
        ce_totals = torch.zeros(7)
        weights = [0.1] * 7
        slots = torch.arange(7)
        for length in (6, 2, 0):
            # Different per-batch distributions and slot counts distinguish
            # token-weighted means from averaging microbatch means.
            mask = (slots < length).reshape(1, 1, 7)
            prob = 0.25 + 0.05 * slots + 0.02 * length
            draft = torch.stack((prob, 1 - prob), dim=-1).log().reshape(1, 1, 7, 2)
            teacher = torch.zeros_like(draft)
            count = mask.sum((0, 1)).float()
            distance = (prob - 0.5).abs() * count
            ce_sum = -prob.log() * count  # Label 0 has probability prob.
            ce_totals += ce_sum
            counts += count
            distances += distance
            if name == "dspark":
                outputs = DSparkForwardOutput(
                    draft_logits=draft, aligned_target_logits=teacher,
                    target_ids=torch.zeros_like(mask, dtype=torch.long),
                    eval_mask=mask, block_keep_mask=mask.any(-1),
                )
                compute_dspark_loss(outputs=outputs, loss_decay_gamma=4.0,
                                    ce_loss_alpha=0.1, l1_loss_alpha=0.9, confidence_head_alpha=0.)
            elif name == "dflash2":
                config = SimpleNamespace(
                    draft_ce_weight=0.1, draft_tv_weight=1.8, selector_ce_weight=1., selector_tv_weight=0.,
                    position_weighting="dpace", dpace_alpha=0.5, selector_miss_policy="strict", selector_top_k=1,
                )
                model = SimpleNamespace(config=config, compute_logits=torch.nn.Identity(),
                                        selector=lambda logits, hidden, prev, ids: logits.gather(-1, ids))
                labels = torch.zeros_like(mask, dtype=torch.long)
                compute_loss(chunk_loss(model, draft, teacher, labels, labels, mask), config)
            else:
                sums = torch.stack((ce_sum, distance, count))
                if name == "dmtp7":
                    compute_dmtp7_loss((sums, count), weights, weights, confidence_weight=1.)
                else:
                    compute_mtp7_loss((sums, count), weights, weights)

        logged = metrics.flush()
        for slot, count in enumerate(counts):
            ce = float(ce_totals[slot] / count) if count else 0.
            self.assertAlmostEqual(logged[f"train/ce@{slot + 1}"], ce, places=6)
            tv = float(distances[slot] / count) if count else 0.
            accept = 1. - tv if count else 0.
            self.assertAlmostEqual(logged[f"train/tv_loss@{slot}"], tv, places=6)
            self.assertAlmostEqual(logged[f"train/accept_rate@{slot}"], accept, places=6)
            if name == "mtp7":
                self.assertAlmostEqual(logged[f"train/tv@{slot + 1}"], tv, places=6)
