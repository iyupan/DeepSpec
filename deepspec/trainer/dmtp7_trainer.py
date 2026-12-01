from deepspec.modeling.dmtp.loss import compute_dmtp7_loss
from deepspec.modeling.dmtp.qwen3 import Qwen3DMTP7Model, build_draft_config
from deepspec.trainer.dspark_trainer import Qwen3DSparkTrainer


class Qwen3DMTP7Trainer(Qwen3DSparkTrainer):
    def build_models(self):
        model, tokenizer = super().build_models()
        if tokenizer.convert_tokens_to_ids("<|fim_pad|>") != model.mask_token_id:
            raise ValueError("Configured mask token does not match the target tokenizer")
        return model, tokenizer

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args)
        return Qwen3DMTP7Model(config)

    def run_batch(self, batch):
        outputs = self.model(
            input_ids=batch["input_ids"], target_hidden_states=batch["target_hidden_states"],
            loss_mask=batch["loss_mask"], target_last_hidden_states=batch["target_last_hidden_states"],
        )
        model = self.args.model
        return compute_dmtp7_loss(outputs, model.ce_weights, model.tv_weights, model.confidence_head_alpha)
