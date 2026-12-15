"""Native MTP-first 6-slot DMTP using MTP output hidden states as SWA context."""

import torch
import torch.nn.functional as F

from deepspec.modeling.dmtpcontext.config import resolve_context_source
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.modeling.dspark.common import create_dspark_attention_mask, create_position_ids, sample_anchor_positions


class QwenDMTPContextModel(QwenDMTPSWAModel):
    first_prediction_slot = 0
    window_mode = "query"

    def __init__(self, config):
        config.context_source = resolve_context_source(getattr(config, "context_source", "mtp_hidden"))
        config.target_layer_ids = []
        super().__init__(config)
        # Slot 0 already fuses (mtp_hidden[a-1], T1) and directly predicts T2.
        self.first_prediction_slot = 0

    def apply_resume_config(self, requested):
        for key in ("context_source", "block_size"):
            if getattr(self.config, key, None) != getattr(requested, key, None):
                raise ValueError(f"DMTPContext checkpoint differs in {key}")
        super().apply_resume_config(requested)

    def _slot_inputs(self, input_ids, anchors, keep, mtp_hidden):
        rows = torch.arange(input_ids.size(0), device=input_ids.device)[:, None]
        next_pos = (anchors + 1).clamp_max(input_ids.size(1) - 1)
        t1_ids = input_ids[rows, next_pos].masked_fill(~keep, self.mask_token_id)
        t1_emb = self.embed_tokens(t1_ids)
        slot0 = self.prev_proj(
            torch.cat((self.prev_norm(mtp_hidden.detach()), self.emb_norm(t1_emb)), dim=-1)
        )
        masks = self.embed_tokens.weight[self.mask_token_id].expand(*anchors.shape, self.block_size - 1, -1)
        slots = torch.cat((slot0.unsqueeze(-2), masks), dim=-2).flatten(1, 2)
        return self.slot_input_norm(slots)

    def forward(self, input_ids, loss_mask, target_last_hidden_states, mtp_hidden_states,
                mtp_context_states=None):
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
            window_mode=self.window_mode, device=input_ids.device,
        )
        position_ids = torch.cat((pos.expand(batch, -1), create_position_ids(anchors, self.block_size)), 1)
        if self.config.context_source == "mtp_fused":
            if mtp_context_states is None:
                raise ValueError("DMTPContext with context_source='mtp_fused' requires mtp_context_states")
            source = mtp_context_states
        else:
            source = mtp_hidden_states
        # Both mtp_hidden_states and mtp_context_states are left-padded by 1 so index `a`
        # holds the native MTP state for (h_{a-1}, A). Shift back by 1 (right-pad by 1) so
        # context index `k` in [0, a-1] aligns with MTP positions 0..a-1, ending at (h_{a-1}, A).
        mtp_context = F.pad(source[:, 1:].detach(), (0, 0, 0, 1))
        output = self._run_layers(
            position_ids=position_ids,
            attention_mask=mask,
            noise_embedding=self._slot_inputs(input_ids, anchors, keep, hidden),
            target_hidden_states=self.hidden_norm(self.fc(mtp_context)),
        )
        return self._supervise_blocks(input_ids, loss_mask, target_last_hidden_states,
                                      output, t1_pos, keep, sampler_mask=sampler_mask)
