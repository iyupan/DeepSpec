import torch

from deepspec.data import CacheCollator
from deepspec.modeling.mtp.loss import compute_mtp7_loss
from deepspec.modeling.mtp.qwen3 import Qwen3MTP7Model, build_draft_config
from deepspec.modeling.mtp.qwen3.checkpoint import load_native_mtp
from deepspec.trainer.base_trainer import BaseTrainer


class Qwen3MTP7Trainer(BaseTrainer):
    data_collator_cls = CacheCollator

    def _build_draft_model(self, *, target_config, model_args):
        self.cache_vocab_loss = model_args.get("cache_vocab_loss", False)
        return Qwen3MTP7Model(build_draft_config(target_config, model_args))

    def build_models(self):
        model, tokenizer = super().build_models()
        if self.resume_checkpoint_dir is None and model.native_qwen_mtp:
            load_native_mtp(model, self.args.model.target_model_name_or_path)
        return model, tokenizer

    def _wrap_with_fsdp(self, model):
        # In NO_SHARD these weights are already replicated on every rank.
        # A mixed frozen/trainable flat parameter would still compute and
        # all-reduce gradients for the embedding and vocabulary projection.
        ignored = None
        if self.cache_vocab_loss and self.args.train.sharding_strategy == "no_shard":
            ignored = [module for module in (model.embed_tokens, model.lm_head)
                       if not module.weight.requires_grad]
        return super()._wrap_with_fsdp(model, ignored_modules=ignored)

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
            cache_vocab_loss=self.cache_vocab_loss,
        )
        config = self.draft_model.config
        return compute_mtp7_loss(outputs, config.ce_weights, config.tv_weights)
