"""Native MTP-first 7-slot hidden DMTP with shared context KV, SWA, sandwich/input norm and sink bias."""

import torch
from torch import nn

from deepspec.modeling.dmtp_residual.modeling import QwenDMTPResidualModel
from deepspec.modeling.dspark.common import create_dspark_attention_mask, create_position_ids, sample_anchor_positions


class QwenDMTPShareModel(QwenDMTPResidualModel):
    first_prediction_slot = 1

    def __init__(self, config):
        config.known_prefix_tokens = 2
        config.layout = "hidden"
        config.slot_input_norm = True
        config.sandwich_norm = True
        config.shared_context_kv = True
        config.add_swa_attention_sink_bias = True
        if getattr(config, "context_window", None) is None or config.context_window < config.block_size:
            raise ValueError("QwenDMTPShareModel requires context_window >= block_size")
        if len(set(config.layer_types)) != 1 or config.layer_types[0] != "sliding_attention":
            raise ValueError("QwenDMTPShareModel requires uniform sliding_attention layers")
        super().__init__(config)
        for layer in self.layers:
            nn.init.zeros_(layer.self_attn.attention_sink_bias)

    def apply_resume_config(self, requested):
        for key in (
            "known_prefix_tokens",
            "layout",
            "context_window",
            "sliding_window",
            "slot_input_norm",
            "sandwich_norm",
            "shared_context_kv",
            "add_swa_attention_sink_bias",
            "head_dim",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "rope_parameters",
        ):
            if getattr(self.config, key, None) != getattr(requested, key, None):
                raise ValueError(f"DMTPShare checkpoint differs in {key}")
        super(QwenDMTPResidualModel, self).apply_resume_config(requested)

    def forward(self, input_ids, target_hidden_states, loss_mask, target_last_hidden_states,
                mtp_hidden_states):
        batch, length = input_ids.shape
        pos = torch.arange(length, device=input_ids.device)
        sampler_mask = loss_mask * (pos > 0)
        anchors, keep = sample_anchor_positions(
            seq_len=length, loss_mask=sampler_mask, num_anchors=self.num_anchors,
            device=input_ids.device, padding_multiple=self.anchor_padding_multiple,
            candidate_mask_fn=self.anchor_candidate_mask,
        )
        rows = torch.arange(batch, device=input_ids.device)[:, None]
        hidden = mtp_hidden_states[rows, anchors]
        t1_pos = (anchors + 1).clamp_max(length - 1)
        self._record_native_step(hidden, target_last_hidden_states[rows, anchors],
                                 input_ids[rows, t1_pos], keep)
        mask = create_dspark_attention_mask(
            anchor_positions=anchors, block_keep_mask=keep, seq_len=length,
            block_size=self.block_size, context_window=self.config.context_window,
            window_mode="query", device=input_ids.device,
        )
        position_ids = torch.cat((pos.expand(batch, -1), create_position_ids(anchors, self.block_size)), 1)
        projected = self.fc(target_hidden_states)
        predecessor = (anchors - 1).clamp_min(0)
        output = self._run_layers(
            position_ids=position_ids,
            attention_mask=mask,
            noise_embedding=self._slot_inputs(
                input_ids, anchors, keep, hidden, prev_projected=projected[rows, predecessor],
            ),
            target_hidden_states=self.hidden_norm(projected),
        )
        return self._supervise_blocks(input_ids, loss_mask, target_last_hidden_states,
                                      output, t1_pos, keep, sampler_mask=sampler_mask)
