import torch
from torch.nn import functional as F

from deepspec.modeling.dflash2.loss import compute_loss
from deepspec.modeling.dmtpcontext.config import build_draft_config
from deepspec.modeling.dmtpcontext.modeling import QwenDMTPContextModel
from deepspec.modeling.mtp.qwen3.attention import causal_prefix_mask
from deepspec.trainer.dflash2_trainer import draft_selector_environment_options
from deepspec.trainer.dmtp_residual_trainer import QwenDMTPResidualTrainer


class QwenDMTPContextTrainer(QwenDMTPResidualTrainer):
    environment_options = {
        **draft_selector_environment_options("DMTPCONTEXT"),
        "DMTPCONTEXT_CONTEXT_SOURCE": "model.context_source",
    }

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args, resume_dir=self.resume_checkpoint_dir)
        return QwenDMTPContextModel(config)

    @torch.no_grad()
    def _prepare_training_batch(self, batch):
        if self.target_backbone is not None:
            output = self.target_backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
                output_hidden_states=False,
            )
            batch = dict(
                batch,
                target_last_hidden_states=output.last_hidden_state.detach().to(self.precision_dtype),
            )
        teacher = batch["target_last_hidden_states"]
        length = teacher.size(1) - 1
        use_fused = self.draft_model.config.context_source == "mtp_fused"
        if length:
            tokens = batch["input_ids"][:, 1:]
            previous = teacher[:, :-1]
            pos = torch.arange(length, device=teacher.device)[None]
            mask = causal_prefix_mask(length, teacher.device)
            if use_fused:
                native = self.native_mtp
                embedding = native.emb_norm(native.embed_tokens(tokens))
                normed_prev = native.prev_norm(previous)
                inputs = (embedding, normed_prev) if native.native_qwen_mtp else (normed_prev, embedding)
                fused = native.prev_proj(torch.cat(inputs, dim=-1))
                rotary = native.rotary_emb(fused, pos)
                update, _ = native.attention(native.input_norm(fused), rotary, (), mask)
                hidden = fused + update
                hidden = hidden + native.mlp(native.mlp_norm(hidden))
                hidden = native.output_norm(hidden)
                batch["mtp_hidden_states"] = F.pad(hidden, (0, 0, 1, 0))
                batch["mtp_context_states"] = F.pad(fused, (0, 0, 1, 0))
            else:
                hidden, _ = self.native_mtp.draft_step(previous, tokens, pos, (), mask)
                batch["mtp_hidden_states"] = F.pad(hidden, (0, 0, 1, 0))
        else:
            batch["mtp_hidden_states"] = torch.zeros_like(teacher)
            if use_fused:
                batch["mtp_context_states"] = torch.zeros_like(teacher)
        return batch

    def run_batch(self, batch):
        kwargs = {
            key: batch[key]
            for key in ("input_ids", "loss_mask", "target_last_hidden_states", "mtp_hidden_states")
        }
        if "mtp_context_states" in batch:
            kwargs["mtp_context_states"] = batch["mtp_context_states"]
        return compute_loss(self.model(**kwargs), self.draft_model.config)
