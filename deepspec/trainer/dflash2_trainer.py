from deepspec.modeling.dflash2 import Qwen3DFlash2Model, build_draft_config
from deepspec.modeling.dflash2.config import LOSS_WEIGHTS
from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.trainer.dspark_trainer import Qwen3DSparkTrainer


def draft_selector_environment_options(prefix):
    return {
        f"{prefix}_{key.upper()}": f"model.{key}"
        for key in (
            *LOSS_WEIGHTS,
            "position_weighting",
            "dpace_alpha",
            "loss_decay_gamma",
            "selector_miss_policy",
            "top_k",
        )
    }


class Qwen3DFlash2Trainer(Qwen3DSparkTrainer):
    environment_options = draft_selector_environment_options("DFLASH2")

    def _build_draft_model(self, *, target_config, model_args):
        draft_config = build_draft_config(target_config, model_args)
        return Qwen3DFlash2Model(draft_config)

    def _wrap_with_fsdp(self, model):
        ignored = None
        if self.args.train.sharding_strategy == "no_shard":
            # These frozen tables are replicated already. Keep them out of
            # the flat parameter so its gradient only covers trainable weights.
            ignored = [
                module for module in (model.embed_tokens, model.lm_head)
                if not module.weight.requires_grad
            ]
        return super()._wrap_with_fsdp(model, ignored_modules=ignored)

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"],
            target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"],
            target_last_hidden_states=batch.get("target_last_hidden_states"),
        )
        return compute_loss(outputs, self.draft_model.config)
