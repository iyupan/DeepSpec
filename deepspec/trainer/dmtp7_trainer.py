from deepspec.modeling.dflash2.loss import compute_loss as compute_selector_loss
from deepspec.modeling.dmtp.loss import compute_dmtp7_loss
from deepspec.modeling.dmtp.qwen3 import Qwen3DMTP7Model, build_draft_config
from deepspec.trainer.dflash2_trainer import draft_selector_environment_options
from deepspec.trainer.dspark_trainer import Qwen3DSparkTrainer


class Qwen3DMTP7Trainer(Qwen3DSparkTrainer):
    environment_options = {
        **draft_selector_environment_options("DMTP7"),
        "DMTP7_LAYOUT": "model.layout",
        "DMTP7_USE_SELECTOR": "model.use_selector",
        "DMTP7_SELECTOR_RANK": "model.selector_rank",
    }

    def build_models(self):
        model, tokenizer = super().build_models()
        if tokenizer.convert_tokens_to_ids("<|fim_pad|>") != model.mask_token_id:
            raise ValueError("Configured mask token does not match the target tokenizer")
        return model, tokenizer

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args)
        return Qwen3DMTP7Model(config)

    def _wrap_with_fsdp(self, model):
        train = self.args.train
        ignored = None
        if train.sharding_strategy == "no_shard" and train.get("fsdp_ignore_frozen_vocab", False):
            # These replicated tables still serve the forward pass. Exclude them
            # from the flat gradient buffer shared by the trainable parameters.
            ignored = [table for table in (model.embed_tokens, model.lm_head)
                       if not table.weight.requires_grad]
        return super()._wrap_with_fsdp(model, ignored_modules=ignored)

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"], target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"], target_last_hidden_states=batch["target_last_hidden_states"],
        )
        if getattr(self.draft_model.config, "use_selector", False):
            return compute_selector_loss(outputs, self.draft_model.config)
        model = self.args.model
        return compute_dmtp7_loss(outputs, model.ce_weights, model.tv_weights, model.confidence_head_alpha)
