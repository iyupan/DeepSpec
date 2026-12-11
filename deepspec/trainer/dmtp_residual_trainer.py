import torch
from torch.nn import functional as F
from transformers import AutoConfig

from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.modeling.dmtp_residual.checkpoint import load_dflash2_weights
from deepspec.modeling.dmtp_residual.config import build_draft_config
from deepspec.modeling.dmtp_residual.modeling import PredictorRotaryEmbedding, QwenDMTPResidualModel
from deepspec.modeling.mtp.qwen3.attention import causal_prefix_mask
from deepspec.modeling.mtp.qwen3.checkpoint import load_native_mtp
from deepspec.modeling.mtp.qwen3.config import build_decoder_config
from deepspec.modeling.mtp.qwen3.modeling import Qwen3MTP7Model
from deepspec.trainer.dflash2_trainer import Qwen3DFlash2Trainer, draft_selector_environment_options


class QwenDMTPResidualTrainer(Qwen3DFlash2Trainer):
    environment_options = {
        **draft_selector_environment_options("DMTP"),
        "DMTP_LAYOUT": "model.layout",
        "DMTP_CONTEXT_WINDOW": "model.context_window",
        "DMTP_SHARED_CONTEXT_KV": "model.shared_context_kv",
    }

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args, resume_dir=self.resume_checkpoint_dir)
        model = QwenDMTPResidualModel(config)
        if self.resume_checkpoint_dir is None and model_args.get("draft_init_path"):
            load_dflash2_weights(model, model_args.draft_init_path)
        return model

    def build_models(self):
        if not self.train_data_path:
            raise ValueError("DMTP requires online target hidden states and right-padded JSONL conversations")
        draft, tokenizer = super().build_models()
        path = self.args.model.target_model_name_or_path
        config = build_decoder_config(AutoConfig.from_pretrained(path))
        if not getattr(config, "native_qwen_mtp", False):
            raise ValueError("This DMTP recipe requires the native Qwen MTP checkpoint")
        native = Qwen3MTP7Model(config, include_vocab_tables=False)
        native.rotary_emb = PredictorRotaryEmbedding(config)
        native.attention.use_fp32_rotary = True
        load_native_mtp(native, path)
        self.native_mtp = native.to(self.device, self.precision_dtype).requires_grad_(False).eval()
        self.native_mtp.embed_tokens = self.target_backbone.get_input_embeddings()
        return draft, tokenizer

    @torch.no_grad()
    def _prepare_training_batch(self, batch):
        batch = super()._prepare_training_batch(batch)
        teacher = batch["target_last_hidden_states"]
        length = teacher.size(1) - 1
        if length:
            pos = torch.arange(length, device=teacher.device)[None]
            hidden, _ = self.native_mtp.draft_step(
                teacher[:, :-1], batch["input_ids"][:, 1:], pos, (),
                causal_prefix_mask(length, teacher.device),
            )
            batch["mtp_hidden_states"] = F.pad(hidden, (0, 0, 1, 0))
        else:
            batch["mtp_hidden_states"] = torch.zeros_like(teacher)
        return batch

    def run_batch(self, batch):
        keys = ("input_ids", "target_hidden_states", "loss_mask", "target_last_hidden_states", "mtp_hidden_states")
        return compute_loss(self.model(**{key: batch[key] for key in keys}), self.draft_model.config)
