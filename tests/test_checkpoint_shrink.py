import tempfile
import unittest
from pathlib import Path

from deepspec.trainer.ckpt_manager import _resume_micro_step
from deepspec.utils.distributed import StatelessResumableDistributedSampler


class TestCheckpointShrink(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.checkpoint = dict(next_micro_step=8000, world_size=32, local_batch_size=1,
                               global_batch_size=512, sharding_strategy="no_shard")

    def resume(self, checkpoint=None, world=16, local=1, accumulation=32, strategy="no_shard"):
        return _resume_micro_step(
            self.checkpoint if checkpoint is None else checkpoint,
            checkpoint_dir=self.directory, world_size=world, local_batch_size=local,
            gradient_accumulation_steps=accumulation, sharding_strategy=strategy,
        )

    def test_new_and_legacy_step_500(self):
        self.assertEqual(self.resume(), 16000)
        legacy = {key: self.checkpoint[key] for key in ("next_micro_step", "world_size", "local_batch_size")}
        # Same-size legacy restores never needed the saved recipe.
        self.assertEqual(self.resume(legacy, world=32, accumulation=16), 8000)
        (self.directory / "train_config.py").write_text(
            'train = dict(global_batch_size=8, sharding_strategy="full_shard")\n'
            'train["global_batch_size"] = 512\ntrain["sharding_strategy"] = "no_shard"\n'
        )
        self.assertEqual(self.resume(legacy), self.resume())

    def test_resume_preserves_global_samples_across_epochs(self):
        dataset = range(53)
        def order(world, start, local, n):
            streams = [StatelessResumableDistributedSampler(
                dataset, world, rank, total_size=48, start_global_offset_samples=start * local,
                num_samples=n // world,
            ) for rank in range(world)]
            return [row for group in zip(*streams) for row in group]
        for step in (0, 2, 3, 4, 6, 7):
            with self.subTest(step=step):
                saved = dict(self.checkpoint, local_batch_size=2, global_batch_size=16,
                             world_size=4, next_micro_step=step * 2)
                resumed = self.resume(saved, world=2, local=2, accumulation=4)
                self.assertEqual(resumed, step * 4)
                self.assertEqual(order(4, step * 2, 2, 64), order(2, resumed, 2, 64))

    def test_incompatible_checkpoints(self):
        with self.assertRaisesRegex(ValueError, "global batch size"):
            self.resume(accumulation=16)
        with self.assertRaisesRegex(ValueError, "no_shard"):
            self.resume(strategy="full_shard")
        with self.assertRaisesRegex(ValueError, "no_shard"):
            self.resume(dict(self.checkpoint, sharding_strategy="full_shard"))
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.resume(dict(self.checkpoint, next_micro_step=8001))
        with self.assertRaisesRegex(ValueError, "local batch size"):
            self.resume(local=2)
        with self.assertRaisesRegex(ValueError, "expand"):
            self.resume(world=64)
