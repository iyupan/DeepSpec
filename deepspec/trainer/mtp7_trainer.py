import torch

from deepspec.data import CacheCollator
from deepspec.modeling.mtp.loss import compute_mtp7_loss
from deepspec.modeling.mtp.qwen3 import Qwen3MTP7Model, build_draft_config
from deepspec.trainer.base_trainer import BaseTrainer


class Qwen3MTP7Trainer(BaseTrainer):
    data_collator_cls = CacheCollator

    def _build_draft_model(self, *, target_config, model_args):
        return Qwen3MTP7Model(build_draft_config(target_config, model_args))

    @torch.no_grad()
    def _prepare_training_batch(self, batch):
        if self.target_backbone is None:
            return batch
        output = self.target_backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                      use_cache=False, output_hidden_states=False)
        return dict(batch, target_last_hidden_states=output.last_hidden_state.to(self.precision_dtype))

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"], target_last_hidden_states=batch["target_last_hidden_states"],
            loss_mask=batch["loss_mask"], attention_mask=batch["attention_mask"],
        )
        config = self.draft_model.config
        return compute_mtp7_loss(outputs, config.ce_weights, config.tv_weights)
